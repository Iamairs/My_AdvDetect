"""Produce heads on disjoint normal scene folds from frozen coordinates and clean outputs."""

import json
from pathlib import Path
import numpy as np
from common import (
    CFG,
    OUT,
    OLD,
    MODELS,
    P,
    S,
    CACHE,
    PLAN,
    CHECKS,
    read_json,
    sha,
    require,
    split,
    threshold,
)
from self_reference import SELF

HEADS = OUT / "heads"


def export(name):
    cfg = PLAN["models"][name]
    checkpoint = cfg["checkpoint"]
    file = CACHE / f"{name}_frozen.npz"
    require(sha(file) == cfg["file_hash"], file)
    with np.load(file) as state:
        projection = state["proj2"]
    # Only clean rows are read for fitting. The old evaluation archive supplies scene IDs.
    ev = CACHE / f"{name}_evaluation.npz"
    require(sha(ev) == CHECKS[ev.name], ev)
    scene = np.load(ev)["scene"]
    parts = split(scene)
    feature = OLD / f"{name}_features.npz"
    require(sha(feature) == CHECKS[feature.name], feature)
    n = len(scene)
    with np.load(feature) as d:
        z = d["logits"][:n].astype(float)
        h = d["x2"][:n]
    meta = read_json(OUT / f"{name}_views.json")
    require(meta["checkpoint"] == checkpoint, "weights")
    file = OUT / f"{name}_views.npz"
    require(sha(file) == meta["sha256"], "translations")
    m = cfg["n_cal"]
    with np.load(file) as d:
        views = d["views"][m : m + n].astype(float)
        mean = d["mean2"][m : m + n].astype(float)
    delta = z - views.mean(1)
    delta -= delta.mean(1, keepdims=True)
    raw = np.column_stack([np.mean((h - mean) ** 2, axis=1), np.sum(delta**2, axis=1)])
    change = (views.argmax(2) != z.argmax(1)[:, None]).all(1) & (
        views.mean(1).argmax(1) != z.argmax(1)
    )
    heads = []
    for fold, test in enumerate(parts):
        adapt = parts[(fold + 2) % 3]
        cal = parts[(fold + 1) % 3]
        require(not np.intersect1d(scene[adapt], scene[cal]).size, "clean roles")
        unit = np.quantile(raw[adapt], SELF["quantile"], axis=0)
        scaled = (raw[cal] / unit).max(1)
        cutoff = threshold(scaled / (1 + scaled) + change[cal])
        f = HEADS / f"{name}_fold{fold+1}.npz"
        np.savez(
            f,
            checkpoint=checkpoint,
            tap=meta["taps"][-1],
            scale=unit,
            projection=projection,
            cutoff=cutoff,
            shifts=np.array(S["translations"]),
            alpha=CFG["alpha"],
        )
        heads.append(
            dict(
                model=name,
                file=f.name,
                sha256=sha(f),
                scale=unit.tolist(),
                threshold=cutoff,
                n_fit=len(adapt),
                n_cal=len(cal),
                n_test=len(test),
                bytes=f.stat().st_size,
            )
        )
    return heads


if __name__ == "__main__":
    HEADS.mkdir(exist_ok=True, parents=True)
    rows = [r for name in MODELS for r in export(name)]
    (HEADS / "manifest.json").write_text(json.dumps(rows, indent=2), "utf8")
    print(len(rows), "clean-only fold heads exported")
