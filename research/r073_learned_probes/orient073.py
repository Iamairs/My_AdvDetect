"""冻结后基于反射端点的单图方向量。统计量全部从已存的正常拟合矩恢复。"""

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from ops073 import HERE, OUT, T, base as b
from fit073 import SEEDS, ORIG, save_torch
from calibrate073 import frozen, load, files, CAL, RATES
from evaluate073 import groups
from stages071 import cutoff, pack, unpack, stamp

Q = yaml.safe_load((HERE / "orientation.yaml").read_text(encoding="utf-8"))
DST = OUT / Q["folder"]
LOCK = DST / "frozen.json"
TYPES = Q["transforms"]
NAMES = ["closest", *[k + "_" + r for k in TYPES for r in ("oriented", "drop", "radial")]]
b.check(T["seed"] == SEEDS[0], "seed")


def signature():
    b.check(frozen() == Q["locked"], "changed parent")
    return {k: b.digest(HERE / k) for k in ("orientation.yaml", "orient073.py")}


def paths(seed):
    base = DST / str(seed)
    return base / "fit.pt", base / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def moments(seed):
    stats = torch.load(files(seed)[0], map_location="cpu", weights_only=True)
    md = torch.load(b.seed_dir(ORIG) / "stats.pt", map_location="cpu", weights_only=True)["md"]
    n = b.S["fit"]
    var = {}
    for k in TYPES:
        s = stats[k]
        # The saved transform is L^{-T}, L L^T = sample covariance + ridge I.
        L = torch.linalg.inv(s["whitening"].T)
        cov = L @ L.T
        cov.diagonal().sub_(s["ridge"])
        torch.testing.assert_close(cov.diagonal().mean() * Q["ridge"], s["ridge"])
        second = (n - 1) / n * cov + torch.outer(s["mu"], s["mu"])
        second.diagonal().add_(Q["ridge"] * second.diagonal().mean())
        torch.linalg.cholesky(second)
        var[k] = second
    return dict(md=md, second=var)


def nearest(x, md):
    s = (x - md["mean"]) / md["std"]
    v = s[:, None, :] - md["centers"][None]
    delta = ((v @ md["inv"]) * v).sum(2)
    cls = delta.argmin(1)
    return delta.min(1).values, v[torch.arange(len(x)), cls]


def pair(x, y, md, second):
    _, v = nearest((x + y) / 2, md)
    diff = x - y
    w = (v @ md["inv"]) / md["std"]
    drop = (w * diff).sum(1)
    scale = ((w @ second) * w).sum(1).clamp_min(Q["eps"]).sqrt()
    radial = (((x + y) / 2 - md["mean"]) * diff).sum(1)
    return dict(oriented=drop / scale, drop=drop, radial=radial)


def scores(x, deltas, stats):
    md = stats["md"]
    result = dict(closest=nearest(x, md)[0])
    for k in TYPES:
        y = x + deltas[k]
        v = pair(x, y, md, stats["second"][k])
        result.update({k + "_" + t: q for t, q in v.items()})
    return result


def observe(seed, tag, stats):
    p = load(seed, tag)
    x = torch.from_numpy(p["signed"]).double()
    deltas = {k: torch.from_numpy(p[k + "_delta"]).double() for k in TYPES}
    values = scores(x, deltas, stats)
    for k in TYPES:
        rev = pair(x + deltas[k], x, stats["md"], stats["second"][k])
        for key, q in rev.items():
            torch.testing.assert_close(q, -values[k + "_" + key], rtol=1e-10, atol=1e-11)
    obs = {k: v.numpy() for k, v in values.items()}
    b.check(set(obs) == set(NAMES) and all(np.isfinite(v).all() for v in obs.values()), "direction")
    return obs


def check_cal(seed):
    file, lim = paths(seed)
    lock = b.read(lim)
    b.check(
        lock["code"] == signature() and lock["fit"] == b.digest(file) and lock["seed"] == seed,
        "direction freeze",
    )
    for tag in CAL:
        b.check(lock["cal"][tag] == b.digest(record(seed, tag)), "direction calibration")
    return lock


def fixed():
    state = b.read(LOCK)
    for seed in SEEDS:
        check_cal(seed)
        b.check(state["limits"][str(seed)] == b.digest(paths(seed)[1]), "limits")
    return b.digest(LOCK)


def read_direction(seed, tag):
    from calibrate073 import observation

    meta = dict(seed=seed, tag=tag, base=b.digest(observation(seed, tag)))
    if tag not in CAL:
        meta["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), meta)


def run():
    from calibrate073 import observation

    code = signature()
    for seed in SEEDS:
        file, lim = paths(seed)
        if lim.exists():
            check_cal(seed)
            continue
        b.check(not LOCK.exists(), "do not replace")
        file.parent.mkdir(parents=True, exist_ok=True)
        stats = moments(seed)
        save_torch(file, stats)
        limits = {}
        cal = {}
        for tag in CAL:
            obs = observe(seed, tag, stats)
            pack(record(seed, tag), obs, dict(seed=seed, tag=tag, base=b.digest(observation(seed, tag))))
            cal[tag] = b.digest(record(seed, tag))
            for rule, alpha in RATES.items():
                limits[tag + "_" + rule] = {k: cutoff(v, alpha) for k, v in obs.items()}
        b.check(code == signature(), "changed")
        b.write(
            lim, dict(seed=seed, fit=b.digest(file), code=code, at=stamp(), cal=cal, limits=limits, names=NAMES)
        )
    if not LOCK.exists():
        b.write(LOCK, dict(at=stamp(), limits={str(s): b.digest(paths(s)[1]) for s in SEEDS}))
    lock = fixed()
    print("direction frozen", stamp(), lock, flush=True)
    for seed in SEEDS:
        stats = torch.load(paths(seed)[0], map_location="cpu", weights_only=True)
        for tag in groups(seed):
            file = record(seed, tag)
            if not file.with_suffix(".json").exists():
                pack(
                    file,
                    observe(seed, tag, stats),
                    dict(seed=seed, tag=tag, freeze=lock, base=b.digest(observation(seed, tag))),
                )
            read_direction(seed, tag)
        print("done", seed, len(groups(seed)), flush=True)
    b.check(fixed() == lock, "changed freeze")


if __name__ == "__main__":
    with threadpool_limits(3):
        run()
