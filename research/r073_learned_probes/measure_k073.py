"""K. 分位反射与同一九维类别得分联合读数。"""

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import rank073 as rank
from rank073 import HERE, DST, OP, Q, SEEDS, b, variants, get_modules
from fit073 import ORIG, save_torch, clean_fit
from ops073 import trunk, tail
from calibrate073 import CAL, RATES, verify_pixels
from evaluate073 import groups, matched
from score073 import chunks
from stages071 import pack, unpack, cutoff, stamp
import analyze071 as old
import conditional073 as prior
import measure_h073 as ordinary
from repeated073 import basis

LOCK = DST / "frozen.json"
NAMES = [k + v for k in OP for v in ("", "_move", "_score_joint")]


def files(seed):
    d = DST / str(seed)
    return d / "fit.pt", d / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def binding(seed):
    return dict(train=rank.identity(seed), score=b.digest(HERE / "measure_k073.py"))


def check_cal(seed):
    sp, tp = files(seed)
    a = b.read(tp)
    b.check(a["binding"] == binding(seed) and a["fit"] == b.digest(sp) and a["names"] == NAMES, "K limits")
    for tag in CAL:
        b.check(a["cal"][tag] == b.digest(record(seed, tag)), "K calibration")
    return a


def fixed():
    state = b.read(LOCK)
    for seed in SEEDS:
        check_cal(seed)
        b.check(state["limits"][str(seed)] == b.digest(files(seed)[1]), "K freeze")
    return b.digest(LOCK)


def read_result(seed, tag):
    req = dict(seed=seed, tag=tag, reference=b.digest(old.path(ORIG, tag)))
    if tag not in CAL:
        req["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), req)


def scores(x, net, probes):
    base, _, z = tail(net, trunk(net, x))
    obs = dict(z=z)
    for name, y in variants(x, probes):
        a, _, q = tail(net, trunk(net, y))
        delta = a - base
        obs[name] = delta.square().mean(1)
        obs[name + "_move"] = (y - x).square().flatten(1).mean(1)
        obs[name + "_after"] = q.argmax(1)
        obs[name + "_delta"] = delta
    return obs


def evidence(obs):
    z = torch.from_numpy(obs["z"]).double()
    return {"score": z @ basis("cpu")}, {k: torch.from_numpy(obs[k + "_delta"]).double() for k in OP}


def join(obs, stats):
    a, d = evidence(obs)
    y = torch.from_numpy(obs["z"]).argmax(1)
    values = prior.score(a, d, y, stats)
    return {k + "_score_joint": values[k + "_score_joint"].numpy() for k in OP}


@torch.inference_mode()
def process(x, net, probes, pace):
    rows = []
    for a, n in chunks(x):
        with b.paced(pace):
            data = scores(a, net, probes)
            rows.append({k: v[:n].cpu().numpy() for k, v in data.items()})
    obs = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    b.check(all(np.isfinite(u).all() for u in obs.values()), "finite K")
    return obs


def calibrate(net, pace):
    d = b.source_data()
    x = clean_fit(d)[0]
    y = b.load_clean(d, "fit")[1].cpu().long()
    for seed in SEEDS:
        sp, tp = files(seed)
        if tp.exists():
            check_cal(seed)
            continue
        b.check(not LOCK.exists(), "no override")
        sign = binding(seed)
        b.setup(seed)
        probes = get_modules(seed)
        a, deltas = evidence(process(x, net, probes, pace))
        stats = prior.fit(a, deltas, y)
        save_torch(sp, stats)
        artifacts = {}
        limits = {}
        for tag in CAL:
            v = b.load_clean(d, tag)[0]
            meta = verify_pixels(tag, v.cpu().numpy())
            obs = process(v, net, probes, pace)
            obs.update(join(obs, stats))
            np.testing.assert_array_equal(obs["z"], old.load(ORIG, tag)["z"])
            pack(record(seed, tag), obs, dict(**meta, seed=seed, binding=sign))
            artifacts[tag] = b.digest(record(seed, tag))
            for rule, alpha in RATES.items():
                limits[tag + "_" + rule] = {k: cutoff(obs[k], alpha) for k in NAMES}
        b.check(sign == binding(seed), "K changed")
        b.write(tp, dict(binding=sign, fit=b.digest(sp), cal=artifacts, names=NAMES, limits=limits, at=stamp()))
        print("K calibrated", seed, stamp(), pace.maximum, flush=True)
    if not LOCK.exists():
        b.write(LOCK, dict(at=stamp(), limits={str(k): b.digest(files(k)[1]) for k in SEEDS}))
    print("K locked", fixed(), flush=True)


def evaluate(net, pace):
    lock = fixed()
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
            if file.with_suffix(".json").exists():
                read_result(seed, tag)
                continue
            x, meta = matched(d, normal, tag, ref[tag])
            obs = process(x, net, probes, pace)
            obs.update(join(obs, stats))
            np.testing.assert_array_equal(obs["z"], ref[tag]["z"])
            pack(file, obs, dict(**meta, seed=seed, freeze=lock, n=len(x), peak=pace.maximum))
            print("K", stamp(), seed, tag, len(x), pace.maximum, round(pace.rest, 1), flush=True)
    b.check(lock == fixed(), "K lock")


def report():
    import analyze073 as core

    fixed()
    rows = []
    for seed in SEEDS:
        p = core.panel(seed)
        lm = core.cuts(seed, p)
        for module in (ordinary, prior):
            more = module.check_cal(seed)
            for tag, v in p.items():
                v.update(module.read_result(seed, tag))
            for rule, name in core.RULES.items():
                lm[rule].update(more["limits"][name])
        for tag, v in p.items():
            v.update(read_result(seed, tag))
        cuts = check_cal(seed)["limits"]
        for rule, name in core.RULES.items():
            lm[rule].update(cuts[name])
        for rule, rate in core.SCANNED.items():
            j = -1 - int(rate * len(p["normal"]["ids"]))
            lm[rule].update(
                {k: float(np.sort(p["normal"][k])[j]) for k in [*NAMES, *prior.NAMES, *ordinary.SCORES]}
            )
        rows.extend(core.detail(seed, p, {r: {k: u[k] for k in NAMES} for r, u in lm.items()}))
        if seed == SEEDS[0]:
            comp = dict(
                rank=Q["readout"]["controls"],
                rank_noisy=["sensor", "rank", "mirror", "proj"],
                rank_score_joint=["mirror_score_joint", "sensor_score_joint", "rank_noisy_score_joint"],
                rank_noisy_score_joint=["mirror_score_joint", "sensor_score_joint", "rank_score_joint"],
            )
            core.save(core.bootstrap(p, lm, comp), "k_intervals")
    d = core.save(rows, "k_detail")
    s = core.save(old.summary(d), "k_summary")
    z = s[(s.seed == SEEDS[0]) & s.rule.isin(["fixed", "same_fp"])]
    print(
        z[["method", "rule", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS]]
        .round(4)
        .to_string(index=False)
    )


def main():
    b.setup(SEEDS[0])
    for seed in SEEDS:
        binding(seed)
    net = b.checked_model()
    pace = b.source_data().Pace()
    calibrate(net, pace)
    evaluate(net, pace)
    report()


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
