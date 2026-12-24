"""Within-anchor comparisons of archived, unshifted MSTAR representations."""
from pathlib import Path
import hashlib
import json
import platform
import shutil

import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / "protocol.yaml"
P = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
OLD, OUT = (ROOT / P[key] for key in ("prior", "output"))
LEVELS = P["levels"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    path = ROOT / P["manifest"]
    counts = OLD / "denominators.csv"
    require(digest(path) == P["manifest_hash"] and digest(counts) == P["counts_hash"], "source")
    m = read(path)
    rows = sorted((r for r in m["records"] if r["model_split"] == "test"),
                  key=lambda r: r["output"])
    require(all(float(r["depression_degrees"]) == 15 and r["target_serial"] for r in rows),
            "depression or serial")
    data = pd.DataFrame(rows)
    data["label"] = data["class"].map(m["class_to_index"])
    return data, pd.read_csv(counts, encoding="utf-8").set_index(["model", "attack"])


def features(model, role, audit, context, archive):
    path = OLD / "observations" / model / (role + ".npz")
    meta = read(path.with_suffix(".json"))
    require(meta["role"] == role and meta["model"] == model and
            meta["checkpoint"] == audit["checkpoint"] and
            digest(path) == meta["sha256"] == audit["inputs"][role], path)
    archive["files"][role] = meta["sha256"]
    archive.setdefault("taps", meta["taps"])
    require(archive["taps"] == meta["taps"], "layer identity")
    rows = context["role"] == role
    ids = context["ids"][rows]
    with np.load(path, allow_pickle=False) as values:
        require(np.array_equal(values["logits"].argmax(1), context["pred"][rows]), "prediction")
        arrays = [values[k].astype(np.float64) for k in LEVELS]
    require(all(np.isfinite(x).all() and len(x) == len(ids) for x in arrays), path)
    return rows, ids, arrays


def natural_distances(data, c, x):
    """Only same-serial cells of the square distance matrices are eligible."""
    n = len(data)
    az = c["az"]
    angle = np.round(np.abs((az[:, None] - az + 180) % 360 - 180), 6)
    different = pd.factorize(c["scene"])[0]
    valid = (angle > 0) & (different[:, None] != different)
    z = np.full((n, n, len(LEVELS)), np.nan)
    for ids in data.groupby(["class", "target_serial"]).indices.values():
        for k, layer in enumerate(x):
            z[ids[:, None], ids, k] = cdist(layer[ids], layer[ids]) / np.sqrt(layer.shape[1])
    valid &= (z > 0).all(axis=2)
    return angle, valid, z


def select(angle, valid, z, ids, ab, pred, label, other, success):
    """Select controls only by angle, early RMS, and explicit outcome strata."""
    gap = angle[ids]
    near = valid[ids] & (gap <= P["angle_deg"])
    cost = np.abs(np.log(np.where(valid[ids], z[ids, :, 0], np.nan)) - np.log(ab[:, :1]))
    match = cost <= np.log(P["max_ratio"])
    wrong = pred != label
    stable = (pred[ids] == label[ids]) & (other == label[ids])
    plans = [
        ("main", near, success),
        ("natural_wrong", near & wrong, success),
        ("same_error", near & (pred == other[:, None]), success),
        ("both_correct", near & ~wrong, stable),
        ("distant", valid[ids] & (gap >= P["distant_min_deg"]), success),
    ]
    for deg in P["angles_check"]:
        plans.append((f"angle_{deg}", valid[ids] & (gap <= deg), success))
    for tag, pool, base in plans + [("nearest_angle", near, success)]:
        eligible = pool if tag == "nearest_angle" else pool & match
        rows = np.flatnonzero(base & eligible.any(1))
        best = np.where(eligible[rows], (gap if tag == "nearest_angle" else cost)[rows],
                        np.inf).argmin(axis=1)
        yield tag, rows, best, int(base.sum()), int((base & pool.any(1)).sum())


def compare(model, tag, data, c, a, attack, ids, ab, j, pos, z, angle):
    i = ids[pos]
    ac = z[i, j]
    ratio = ab[pos] / ac
    return pd.DataFrame(dict(
        model=model, attack=attack, test=tag, anchor=i, control=j, vehicle=data["class"].values[i],
        serial=data.target_serial.values[i], scene=c["scene"][i], fold=c["fold"][i],
        control_scene=c["scene"][j], angle=angle[i, j], label=c["label"][i],
        pred_b=a[pos], pred_c=c["pred"][j],
        **{f"{key}_{k}": arr[:, idx] for key, arr in
           (("ab", ab[pos]), ("ac", ac), ("ratio", ratio)) for idx, k in enumerate(LEVELS)},
        early_mid=ratio[:, 1] / ratio[:, 0], mid_late=ratio[:, 2] / ratio[:, 1],
        win=(ratio[:, 2] > 1).astype(float) + .5 * (ratio[:, 2] == 1),
        cross=(ratio[:, 0] < 1) & (ratio[:, 2] > 1),
        reverse=(ratio[:, 0] > 1) & (ratio[:, 2] < 1)))


def summarize(frame):
    return dict(n=len(frame), anchors=frame.anchor.nunique(), scenes=frame.scene.nunique(),
                controls=frame.control.nunique(), control_scenes=frame.control_scene.nunique(),
                classes=frame.vehicle.nunique(), wrong_c=(frame.label != frame.pred_c).sum(),
                **{k: frame[k].median() for k in ["angle", "ratio_early", "ratio_middle",
                                                    "ratio_late", "early_mid", "mid_late"]},
                **{k: frame[k].mean() for k in ["win", "cross", "reverse"]})


def model_analysis(model, data, counts, archive):
    folder = OLD / model
    path = folder / "context.npz"
    ctx = dict(np.load(path, allow_pickle=False))
    audit = read(folder / "audit.json")
    arch = archive[model] = dict(context=digest(path), checkpoint=audit["checkpoint"], files={})
    normal, idx, x = features(model, "normal", audit, ctx, arch)
    c = {key: arr[normal] for key, arr in ctx.items()}
    require(np.array_equal(idx, np.arange(len(data))) and
            np.array_equal(data.label.values, c["label"]) and
            np.array_equal(data.parent_scene.values, c["scene"]), "manifest order")
    require(np.isfinite(c["az"]).all() and np.array_equal(ctx["pred"], ctx["archived_pred"]),
            "angle or replay")
    angle, valid, z = natural_distances(data, c, x)
    summary, pairs = [], []
    for attack in P["conditions"]:
        rows, ids, y = features(model, attack, audit, ctx, arch)
        require(len(np.unique(ids)) == len(ids) and all(
            np.array_equal(ctx[k][rows], c[k][ids]) for k in ("az", "scene", "label", "fold")),
            "pair identity")
        success, a = ctx["success"][rows], ctx["pred"][rows]
        base = (c["pred"][ids] == c["label"][ids]) & (a != c["label"][ids])
        cnt = counts.loc[model, attack]
        require(len(ids) == cnt.n and success.sum() == cnt.pos and not (success & ~base).any(),
                (model, attack, "denominator"))
        ab = np.stack([np.sqrt(((v - u[ids]) ** 2).mean(1)) for u, v in zip(x, y)], axis=1)
        # Identity outputs have no defined log ratio. Keep them in the denominator.
        ab[ab == 0] = np.nan
        require(np.isfinite(ab[success]).all(), (model, attack, "null success"))
        for tag, pos, j, denom, available in select(
                angle, valid, z, ids, ab, c["pred"], c["label"], a, success):
            frame = compare(model, tag, data, c, a, attack, ids, ab, j, pos, z, angle)
            pairs.append(frame)
            summary.append(dict(model=model, attack=attack, test=tag, base=denom,
                                eligible=available, coverage=len(pos)/denom if denom else np.nan,
                                **summarize(frame)))
    pd.concat(pairs, ignore_index=True).to_csv(OUT / f"{model}.csv.gz", index=False,
                                               encoding="utf-8", compression={"method":"gzip","mtime":0})
    return summary


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CONFIG, OUT / CONFIG.name)
    data, counts = inputs()
    archive, summary = {}, []
    for name in P["models"]:
        summary.extend(model_analysis(name, data, counts, archive))
        print(name, "done", flush=True)
    df = pd.DataFrame(summary)
    require(df.loc[df.test == "main", "base"].sum() == P["total_success"], "total")
    df.to_csv(OUT / "conditions.csv", index=False, encoding="utf-8")
    meta = dict(source=archive, code=digest(Path(__file__)), config=digest(CONFIG),
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scipy=scipy.__version__)
    (OUT / "archive.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
