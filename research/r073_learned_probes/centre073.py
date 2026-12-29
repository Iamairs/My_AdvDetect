"""L. 已训练的反射网络直接填入不动点，不训练或选择新的权重。"""

import argparse
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from ops073 import HERE, OUT, C, base as b, trunk, tail
from probes071 import mask_proj, polytope
from fit073 import ORIG, SEEDS, clean_fit, save_torch
from score073 import chunks
from calibrate073 import CAL, RATES, verify_pixels
from evaluate073 import groups, matched
from stages071 import cutoff, pack, unpack, stamp
import analyze071 as old
from ordinary073 import get_modules
import conditional073 as prior
from repeated073 import basis

CFG = yaml.safe_load((HERE / "centre.yaml").read_text(encoding="utf-8"))
DST = OUT / CFG["folder"]
LOCK = DST / "frozen.json"
OP = CFG["operations"]
COMPARISONS = {k + "_center" + s: k + s for k in OP for s in ("", "_score_joint")}
NAMES = list(COMPARISONS)


def signature():
    b.check(prior.fixed() == CFG["parent"] and OP == prior.OP, "I and H identity")
    return {f: b.digest(HERE / f) for f in ("centre073.py", "centre.yaml", "repeated073.py")}


def files(seed):
    part = DST / str(seed)
    return part / "stats.pt", part / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def fixed():
    sig = signature()
    locks = b.read(LOCK)
    for seed in SEEDS:
        data, limits = files(seed)
        m = b.read(limits)
        b.check(locks["limits"][str(seed)] == b.digest(limits) and m["seed"] == seed, "L seed")
        b.check(m["stats"] == b.digest(data) and m["signature"] == sig and m["names"] == NAMES, "L freeze")
        for tag in CAL:
            b.check(m["cal"][tag] == b.digest(record(seed, tag)), "L calibration")
    return b.digest(LOCK)


def fill(x, model, parity=CFG["parity"]):
    mask = mask_proj(x.device, parity)
    context, mid, width, t, sign = polytope(x, mask)
    bias = model(context) if model is not None else torch.zeros_like(t)
    # The fixed point of logit(t') = b - logit(t) is sigmoid(b / 2).
    center = torch.sigmoid(bias / 2)
    y = mid + (center - 0.5) * width * sign
    active = mask & (width > C["mirror"]["width_floor"])
    return F.pixel_shuffle(torch.where(active, y, F.pixel_unshuffle(x, 2)), 2).clamp(0, 1)


def observe(x, net, models):
    a, _, z = tail(net, trunk(net, x))
    result = {"z": z}
    for key, m in models.items():
        y = fill(x, m)
        v, _, u = tail(net, trunk(net, y))
        q = key + "_center"
        delta = v - a
        result[q] = delta.square().mean(1)
        result[q + "_delta"] = delta
        result[q + "_after"] = u.argmax(1)
        result[q + "_move"] = (y - x).square().flatten(1).mean(1)
    return result


def blocks(obs):
    x = {"score": torch.from_numpy(obs["z"]).double() @ basis("cpu")}
    d = {k + "_center": torch.from_numpy(obs[k + "_center_delta"]).double() for k in OP}
    return x, d


def joined(obs, stats):
    a, d = blocks(obs)
    pred = torch.from_numpy(obs["z"]).argmax(1)
    values = prior.score(a, d, pred, stats)
    return {k: values[k].numpy() for k in NAMES if k.endswith("_joint")}


@torch.inference_mode()
def measure(x, net, probes, pace, stats=None):
    rows = []
    for v, n in chunks(x):
        with b.paced(pace):
            r = observe(v, net, probes)
            rows.append({k: t[:n].cpu().numpy() for k, t in r.items()})
    result = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if stats is not None:
        result.update(joined(result, stats))
    b.check(all(len(v) == len(x) and np.isfinite(v).all() for v in result.values()), "L numeric")
    return result


def load(seed, tag):
    meta = dict(seed=seed, tag=tag, reference=b.digest(old.path(ORIG, tag)))
    if tag not in CAL:
        meta["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), meta)


def calibrate(net, pace):
    sig = signature()
    if LOCK.exists():
        print("checked", fixed())
        return
    d = b.source_data()
    normal = clean_fit(d)[0]
    label = b.load_clean(d, "fit")[1].cpu().long()
    for seed in SEEDS:
        sp, tp = files(seed)
        if tp.exists():
            meta = b.read(tp)
            b.check(sig == meta["signature"] and b.digest(sp) == meta["stats"], "resume L")
            for tag in CAL:
                b.check(meta["cal"][tag] == b.digest(record(seed, tag)), tag)
            continue
        b.setup(seed)
        probes = get_modules(seed)
        b.check(list(probes) == OP, "L controls")
        train = measure(normal, net, probes, pace)
        stats = prior.fit(*blocks(train), label)
        sp.parent.mkdir(exist_ok=True, parents=True)
        save_torch(sp, stats)
        data = {}
        rules = {}
        for tag in CAL:
            x = b.load_clean(d, tag)[0]
            info = verify_pixels(tag, x.cpu().numpy())
            obs = measure(x, net, probes, pace, stats)
            np.testing.assert_array_equal(obs["z"], old.load(ORIG, tag)["z"])
            pack(record(seed, tag), obs, dict(**info, seed=seed, signature=sig))
            data[tag] = b.digest(record(seed, tag))
            for rule, alpha in RATES.items():
                rules[tag + "_" + rule] = {k: cutoff(obs[k], alpha) for k in NAMES}
        b.check(sig == signature(), "L changed")
        b.write(
            tp,
            dict(signature=sig, seed=seed, names=NAMES, stats=b.digest(sp), cal=data, limits=rules, at=stamp()),
        )
        print("normal only", seed, stamp(), pace.maximum, flush=True)
    b.write(LOCK, dict(at=stamp(), limits={str(seed): b.digest(files(seed)[1]) for seed in SEEDS}))
    print("L frozen", fixed(), flush=True)


def evaluate(net, pace):
    freeze = fixed()
    from base057 import source

    d = source()
    normal = d.clean("normal")
    ref = old.available(ORIG, False)
    for seed in SEEDS:
        b.setup(seed)
        probes = get_modules(seed)
        stats = torch.load(files(seed)[0], map_location="cpu", weights_only=True)
        for tag in groups(seed):
            file = record(seed, tag)
            if not file.with_suffix(".json").exists():
                x, meta = matched(d, normal, tag, ref[tag])
                obs = measure(x, net, probes, pace, stats)
                np.testing.assert_array_equal(obs["z"], ref[tag]["z"])
                pack(file, obs, dict(**meta, seed=seed, freeze=freeze, n=len(x)))
            load(seed, tag)
            print("L", stamp(), seed, tag, len(ref[tag]["ids"]), pace.maximum, round(pace.rest, 1), flush=True)
    b.check(freeze == fixed(), "unchanged L")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["calibrate", "evaluate"])
    with threadpool_limits(3):
        action = p.parse_args().action
        b.setup(SEEDS[0])
        network = b.checked_model()
        controller = b.source_data().Pace()
        (calibrate if action == "calibrate" else evaluate)(network, controller)
