"""保持局部能量的反射，过开发条件后独立冻结再计算逐条件得分。"""

import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from orthogonal073 import G, PAIR, TR, DST, b, HERE, dev_path, signature, read_weights, random_axis, batch, loc
from fit073 import SEEDS, ORIG
from calibrate073 import CAL, RATES, verify_pixels
from evaluate073 import groups, matched
from score073 import chunks
from stages071 import pack, unpack, cutoff, stamp
import analyze071 as old

NAMES = [k + suffix for k in PAIR["directions"] for suffix in ("", "_move")]
LOCK = DST / "frozen.json"


def binding(seed):
    state = b.read(dev_path(seed))
    # Pilot gate applies to the first seed. Always retain the repeated seed even if development failed.
    b.check(b.read(dev_path(SEEDS[0]))["active"], "main development criterion")
    b.check(state["seed"] == seed and state["code"] == signature(), "development identity")
    b.check(state["weights"] == {key: b.digest(loc(seed, key)) for key in TR["names"]}, "G weights")
    return dict(code=b.digest(HERE / "measure_g073.py"), dev=b.digest(dev_path(seed)), dev_pass=state["active"])


def limits(seed):
    return DST / str(seed) / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def check_cal(seed):
    lock = b.read(limits(seed))
    b.check(lock["binding"] == binding(seed) and lock["names"] == NAMES, "G limits")
    for tag in CAL:
        b.check(lock["cal"][tag] == b.digest(record(seed, tag)), "calibration G")
    return lock


def fixed():
    state = b.read(LOCK)
    for seed in SEEDS:
        check_cal(seed)
        b.check(state["limits"][str(seed)] == b.digest(limits(seed)), "G freeze")
    return b.digest(LOCK)


def read_result(seed, tag):
    req = dict(seed=seed, tag=tag, reference=b.digest(old.path(ORIG, tag)))
    if tag not in CAL:
        req["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), req)


def modules(seed):
    b.setup(seed)
    code = signature()
    return {k: read_weights(seed, k, code) for k in TR["names"]}


@torch.inference_mode()
def process(x, net, probes, r, ref, pace):
    blocks = []
    for a, n in chunks(x):
        with b.paced(pace):
            obs = batch(a, net, probes, r)
            blocks.append({k: v[:n].cpu().numpy() for k, v in obs.items()})
    vals = {k: np.concatenate([p[k] for p in blocks]) for k in blocks[0]}
    np.testing.assert_array_equal(vals["z"], ref["z"])
    b.check(all(np.isfinite(v).all() for v in vals.values()), "G scores")
    return vals


def calibrate(net, r, pace):
    d = b.source_data()
    for seed in SEEDS:
        if limits(seed).exists():
            check_cal(seed)
            continue
        b.check(not LOCK.exists(), "locked")
        sign = binding(seed)
        probes = modules(seed)
        artifacts = {}
        targets = {}
        for tag in CAL:
            x = b.load_clean(d, tag)[0]
            meta = verify_pixels(tag, x.cpu().numpy())
            v = process(x, net, probes, r, old.load(ORIG, tag), pace)
            file = record(seed, tag)
            pack(file, v, dict(**meta, seed=seed, binding=sign))
            artifacts[tag] = b.digest(file)
            for rule, prob in RATES.items():
                targets[tag + "_" + rule] = {k: cutoff(v[k], prob) for k in NAMES}
        b.check(binding(seed) == sign, "G change")
        b.write(limits(seed), dict(at=stamp(), binding=sign, cal=artifacts, limits=targets, names=NAMES))
        print("G calibrated", seed, stamp(), pace.maximum, flush=True)
    if not LOCK.exists():
        b.write(LOCK, dict(at=stamp(), limits={str(s): b.digest(limits(s)) for s in SEEDS}))
    print("G frozen", fixed(), flush=True)


def evaluate(net, r, pace):
    freeze = fixed()
    from base057 import source

    d = source()
    normal = d.clean("normal")
    ref = old.available(ORIG, False)
    for seed in SEEDS:
        probes = modules(seed)
        for tag in groups(seed):
            file = record(seed, tag)
            if file.with_suffix(".json").exists():
                read_result(seed, tag)
                continue
            tick = time.monotonic()
            x, meta = matched(d, normal, tag, ref[tag])
            v = process(x, net, probes, r, ref[tag], pace)
            pack(file, v, dict(**meta, seed=seed, n=len(x), freeze=freeze, peak=pace.maximum))
            print(
                "G",
                seed,
                tag,
                len(x),
                round(time.monotonic() - tick, 1),
                pace.maximum,
                round(pace.rest, 1),
                flush=True,
            )
    b.check(fixed() == freeze, "G changed")


def report():
    import analyze073 as core

    fixed()
    rows = []
    for seed in SEEDS:
        p = core.panel(seed)
        lm = core.cuts(seed, p)
        gauge = check_cal(seed)
        for tag, v in p.items():
            v.update(read_result(seed, tag))
        for rule, name in core.RULES.items():
            lm[rule].update(gauge["limits"][name])
        for rule, rate in core.SCANNED.items():
            ix = -1 - int(rate * len(p["normal"]["ids"]))
            lm[rule].update({k: float(np.sort(p["normal"][k])[ix]) for k in NAMES})
        rows.extend(core.detail(seed, p, {r: {k: c[k] for k in NAMES} for r, c in lm.items()}))
        if seed == SEEDS[0]:
            ev = G["evaluation"]
            comp = {ev["primary"]: [*ev["controls"], *ev["references"], "ortho_move"]}
            core.save(core.bootstrap(p, lm, comp), "g_intervals")
    d = core.save(rows, "g_detail")
    s = core.save(old.summary(d), "g_summary")
    z = s[(s.seed == SEEDS[0]) & s.rule.isin(["fixed", "same_fp"])]
    print(
        z[["rule", "method", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS]]
        .round(4)
        .to_string(index=False)
    )


def main():
    b.setup(SEEDS[0])
    for seed in SEEDS:
        binding(seed)
    net = b.checked_model()
    r = random_axis(b.DEV)
    pace = b.source_data().Pace()
    calibrate(net, r, pace)
    evaluate(net, r, pace)
    del net
    report()


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
