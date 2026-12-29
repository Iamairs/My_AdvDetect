"""先固定两种子的 H 阈值。保持原图和反射图的计算顺序。"""

import time

import torch
import numpy as np
from threadpoolctl import threadpool_limits

from ordinary073 import DST, NAMES, READ, SEEDS, b, HERE, fitted, get_modules, load_stats, all_scores
from fit073 import ORIG
from calibrate073 import CAL, RATES, load, verify_pixels
from evaluate073 import groups, matched
from score073 import chunks
from stages071 import pack, unpack, cutoff, stamp
import analyze071 as old

LOCK = DST / "frozen.json"
SCORES = ["sensor", "sensor_move", "sensor_cov", *[k + r for k in NAMES for r in ("_profile", "_pooled")]]
COMPARISONS = {
    READ["primary"]: READ["controls"] + READ["references"],
    "mirror_profile": [
        "mirror",
        "mirror_cov",
        "mirror_pooled",
        "pixel_profile",
        "mirror_fixed_profile",
        "md",
        "proj",
    ],
    "sensor": ["mirror", "pixel", "sensor_move", "proj"],
    "sensor_cov": ["mirror_cov", "sensor", "sensor_profile"],
    "pixel_profile": ["pixel", "pixel_cov", "pixel_pooled", "mirror_fixed_profile"],
}


def limits(seed):
    return DST / str(seed) / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def binding(seed):
    return dict(fit=fitted(seed), score=b.digest(HERE / "measure_h073.py"))


def check_cal(seed):
    state = b.read(limits(seed))
    b.check(state["binding"] == binding(seed) and state["names"] == SCORES, "H signature")
    for tag in CAL:
        b.check(state["cal"][tag] == b.digest(record(seed, tag)), "H calibration")
    return state


def fixed():
    lock = b.read(LOCK)
    for seed in SEEDS:
        check_cal(seed)
        b.check(lock["limits"][str(seed)] == b.digest(limits(seed)), "H freeze")
    return b.digest(LOCK)


def read_result(seed, tag):
    req = dict(seed=seed, tag=tag, reference=b.digest(old.path(ORIG, tag)))
    if tag not in CAL:
        req["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), req)


@torch.inference_mode()
def process(seed, tag, x, net, modules, stats, pace):
    rows = []
    for a, n in chunks(x):
        with b.paced(pace):
            q = all_scores(a, net, modules, stats)
            rows.append({k: v[:n].cpu().numpy() for k, v in q.items()})
    v = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    b.check(all(np.isfinite(t).all() for t in v.values()), "H nonfinite")
    ref = load(seed, tag)
    np.testing.assert_array_equal(v["z"], ref["z"])
    for k in NAMES:
        if k != "sensor":
            np.testing.assert_array_equal(v[k], ref[k])
            np.testing.assert_allclose(v[k + "_cov"], ref[k + "_cov"], rtol=1e-8, atol=1e-7)
        b.check(np.all(v[k + "_profile"] <= v[k + "_pooled"] + 1e-7), "profile likelihood")
    return v


def collect(net, pace, calibration):
    if calibration:
        d = b.source_data()
    else:
        freeze = fixed()
        from base057 import source

        d = source()
        normal = d.clean("normal")
        orig = old.available(ORIG, False)
    for seed in SEEDS:
        if calibration and limits(seed).exists():
            check_cal(seed)
            continue
        b.setup(seed)
        sign = binding(seed)
        stats = load_stats(seed)
        modules = get_modules(seed)
        artifacts = {}
        values = {}
        for tag in CAL if calibration else groups(seed):
            file = record(seed, tag)
            tick = time.monotonic()
            if calibration:
                b.check(not LOCK.exists(), "no overwriting")
                x = b.load_clean(d, tag)[0]
                meta = verify_pixels(tag, x.cpu().numpy())
                meta["binding"] = sign
            else:
                if file.with_suffix(".json").exists():
                    read_result(seed, tag)
                    continue
                x, meta = matched(d, normal, tag, orig[tag])
                meta["freeze"] = freeze
            v = process(seed, tag, x, net, modules, stats, pace)
            pack(file, v, dict(**meta, seed=seed, peak=pace.maximum, n=len(x)))
            if calibration:
                artifacts[tag] = b.digest(file)
                for rule, prob in RATES.items():
                    values[tag + "_" + rule] = {k: cutoff(v[k], prob) for k in SCORES}
            print(
                "H",
                seed,
                tag,
                len(x),
                round(time.monotonic() - tick, 1),
                pace.maximum,
                round(pace.rest, 1),
                flush=True,
            )
        b.check(sign == binding(seed), "H changed")
        if calibration:
            b.write(limits(seed), dict(binding=sign, cal=artifacts, limits=values, names=SCORES, at=stamp()))
    if calibration and not LOCK.exists():
        b.write(LOCK, dict(limits={str(k): b.digest(limits(k)) for k in SEEDS}, at=stamp()))
    print("H locked", fixed(), flush=True)


def report():
    import analyze073 as core

    fixed()
    all_rows = []
    nuisance = []
    for seed in SEEDS:
        p = core.panel(seed)
        lm = core.cuts(seed, p)
        cuts = check_cal(seed)["limits"]
        for tag, v in p.items():
            q = read_result(seed, tag)
            for k in NAMES:
                a = q[k + "_coefficient"]
                nuisance.append(
                    dict(
                        seed=seed,
                        group=tag,
                        method=k,
                        n=len(a),
                        median=np.median(a),
                        active=(a > 0).mean(),
                        fraction=np.median(1 - q[k + "_profile"] / np.maximum(q[k + "_pooled"], 1e-10)),
                    )
                )
            v.update(q)
        for rule, name in core.RULES.items():
            lm[rule].update(cuts[name])
        for rule, rate in core.SCANNED.items():
            j = -1 - int(rate * len(p["normal"]["ids"]))
            lm[rule].update({k: float(np.sort(p["normal"][k])[j]) for k in SCORES})
        all_rows.extend(core.detail(seed, p, {r: {k: u[k] for k in SCORES} for r, u in lm.items()}))
        if seed == SEEDS[0]:
            core.save(core.bootstrap(p, lm, COMPARISONS), "h_intervals")
    core.save(nuisance, "ordinary_effect")
    d = core.save(all_rows, "h_detail")
    s = core.save(old.summary(d), "h_summary")
    z = s[(s.seed == SEEDS[0]) & s.rule.isin(["fixed", "same_fp"])]
    print(
        z[["method", "rule", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS]]
        .round(4)
        .to_string(index=False)
    )


def main():
    b.setup(SEEDS[0])
    net = b.checked_model()
    pace = b.source_data().Pace()
    collect(net, pace, True)
    collect(net, pace, False)
    del net
    report()


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
