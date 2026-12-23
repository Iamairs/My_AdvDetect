"""Score paired, prespecified controls without selecting a winner on evaluation data."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from assets import CFG, OUT, PLAN, CONFIG, HERE, CACHE, sha, load, require
from geometry import blind_controls, circular, local, locals_for_grid


def threshold(z):
    k = int(np.ceil((len(z) + 1) * (1 - CFG["alpha"])))
    require(k <= len(z), "calibration size")
    return np.sort(z)[k - 1]


def split(scene):
    groups = np.random.default_rng(CFG["seed"]).permutation(np.unique(scene))
    require(CFG["folds"] == 3, "three disjoint roles")
    return [np.flatnonzero(np.isin(scene, g)) for g in np.array_split(groups, 3)]


def run(name):
    src, state, ev = load(name)
    feat = dict(np.load(OUT / f"{name}_features.npz"))
    require(str(feat["freeze"]) == CFG["freeze_hash"], "feature freeze")
    keep = ~np.isin(src["train_scene"], src["cal_scene"])
    scenes = src["train_scene"][keep]
    require(not np.intersect1d(ev["scene"], np.r_[scenes, src["cal_scene"]]).size, "scene overlap")
    require(np.array_equal(src["train_angle"][keep], state["az"]), "bank order")
    m = len(src["cal_angle"])
    n = len(ev["label"])
    az = np.r_[src["cal_angle"], np.tile(ev["az"], len(ev["roles"]))]
    order = np.argsort(-np.vstack([src["cal_logits"], feat["logits"]]), axis=1, kind="stable")[
        :, :2
    ]
    layers = []
    for i in range(3):
        cal = (src[f"cal{i}"] - state[f"mean{i}"]) @ state[f"proj{i}"]
        layers.append(np.vstack([cal, feat[f"x{i}"]]))
    table, coverage = locals_for_grid(state, scenes)
    pd.DataFrame(coverage).to_csv(OUT / f"{name}_coverage.csv", index=False)
    base = local(table, layers, order, az)
    error = np.max(abs(base["soft"][m:] - ev["layer_soft"].ravel()))
    require(
        error < 1e-6 and np.allclose(base["top1"][m:], ev["soft_top1"].ravel(), atol=1e-6), name
    )
    t = threshold(base["soft"][:m])
    require(abs(t - PLAN["models"][name]["thresholds"]["layer_soft"]) < 1e-6, "source threshold")
    print(name, "replay error", error, "threshold", t, flush=True)
    est, knn, md = blind_controls(state, layers, order)
    methods = dict(
        original=base["soft"],
        distance=base["distance"],
        top1=base["top1"],
        knn=knn,
        class_md=md,
        inferred=local(table, layers, order, est)["soft"],
    )
    for i, tag in enumerate(["early", "middle", "late"]):
        methods[f"only_{tag}"] = base["layers"][:, :, i].min(1)
        methods[f"drop_{tag}"] = np.delete(base["layers"], i, axis=2).mean(2).min(1)
    for b in CFG["bias_deg"]:
        if b:
            methods[f"offset{b}"] = local(table, layers, order, (az + b) % 360)["soft"]
    for seed in CFG["shuffle_seeds"]:
        shuffled, _ = locals_for_grid(state, scenes, seed)
        methods[f"shuffle{seed}"] = local(shuffled, layers, order, az)["soft"]
    # Use the third, otherwise unused, scene fold to estimate a single domain shift.
    # Classifier logits and reference identity never change. Fit on clean inputs only.
    parts = split(ev["scene"])
    ix = np.arange(len(az) - m).reshape(-1, n)
    adjusted = np.empty_like(ix, dtype=float)
    levels = np.empty(n)
    used = []
    for fold, te in enumerate(parts):
        ca = parts[(fold + 1) % 3]
        adapt = np.random.default_rng(CFG["seed"] + fold).permutation(parts[(fold + 2) % 3])[
            : CFG["n_adjust"]
        ]
        used.append(adapt)
        select = m + np.r_[ca, ix[:, te].ravel()]
        z = [x[select] - x[m + adapt].mean(0) for x in layers]
        q = local(table, z, order[select], az[select])["soft"]
        levels[te] = threshold(q[: len(ca)])
        adjusted[:, te] = q[len(ca) :].reshape(-1, len(te))
    details = dict(
        raw=base["raw"],
        discount=base["discount"],
        second=base["second"],
        layers=base["layers"],
        az=az,
        estimated=est,
        angle_error=circular(az, est),
        order=order,
        shift=adjusted,
        adjust_threshold=levels,
        adjust_ids=used,
        replay_error=error,
    )
    np.savez(OUT / f"{name}_details.npz", **details)
    np.savez(OUT / f"{name}_scores.npz", **methods)
    return {
        p.name: sha(p)
        for p in [
            CACHE / f"{name}_evaluation.npz",
            OUT / f"{name}_features.npz",
            OUT / f"{name}_scores.npz",
            OUT / f"{name}_details.npz",
        ]
    }


if __name__ == "__main__":
    with threadpool_limits(1):
        checks = {p.name: sha(p) for p in [CONFIG, *HERE.glob("*.py")]}
        for name in PLAN["models"]:
            checks.update(run(name))
        (OUT / "checks.json").write_text(json.dumps(checks, indent=2), "utf8")
