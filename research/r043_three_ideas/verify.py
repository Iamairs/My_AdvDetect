"""Recalculate the scores of interest and audit reported denominators and comparisons."""

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from extract import DEST, HERE, OPT, ROOT, sha, archive, require, read_json
from common import split, threshold

DIAG = yaml.safe_load((HERE / "diagnostics.yaml").read_text("utf8"))


def audit():
    _, _, _, _, _, roles, state = archive()
    for key, x in np.load(DEST / "identity.npz").items():
        if key in state:
            require(np.array_equal(state[key], x), key)
    files = [dict(np.load(DEST / f"{tag}.npz")) for tag in roles]
    z, mid, deep, other = (
        np.concatenate([x[k] for x in files]).astype(float) for k in ("z", "mid", "deep", "other")
    )
    with np.load(DEST / "identity.npz") as a:
        w, bias = a["w"].astype(float), a["bias"].astype(float)
    saved = dict(np.load(DEST / "scores.npz"))
    calibrated = dict(np.load(DEST / "calibration_scores.npz"))
    tests = pd.read_csv(DEST / "metrics.csv")
    extra = pd.read_csv(DEST / "external.csv")
    raw = np.arange(len(z))
    y = z.argmax(1)
    alt = z.copy()
    alt[raw, y] = -np.inf
    b = alt.argmax(1)
    margin = z[raw, y] - z[raw, b]
    np.testing.assert_allclose(margin, -saved["low_margin"])
    moved = other[:, 1 : 1 + OPT["shuffle"]["repeats"]].copy()
    top = moved[raw, :, y].copy()
    moved[raw, :, y] = -np.inf
    np.testing.assert_allclose(margin - (top - moved.max(2)).mean(1), saved["shuffle"])
    parts = split(state["scene"][roles["normal"]])
    for f in range(3):
        fit, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
        ix = np.flatnonzero(state["fold"] == f)
        sd = mid[fit].std(axis=0)
        x = (mid - mid[fit].mean(axis=0)) / np.where(sd > 1e-14, sd, 1)
        reg = Ridge(alpha=OPT["ridge"]).fit(x[fit], deep[fit])
        estimate = reg.predict(x[ix])
        predicted = estimate @ w.T + bias
        m = predicted[np.arange(len(ix)), y[ix]] - predicted[np.arange(len(ix)), b[ix]]
        gain = margin[ix] - m
        np.testing.assert_allclose(gain, saved["margin_gain"][ix], atol=1e-4)
        scale = np.linalg.norm(deep[ix] - estimate, axis=1) * np.linalg.norm(
            w[y[ix]] - w[b[ix]], axis=1
        )
        np.testing.assert_allclose(gain / scale, saved["direction"][ix], atol=1e-4)
        for key in saved:
            if key.endswith("_flag"):
                continue
            ref = calibrated[f"{f}_{key}"]
            require(len(ref) == len(cal), key)
            flags = saved[key][ix] > threshold(ref)
            require(np.array_equal(flags, saved[key + "_flag"][ix]), key)
    for r in tests.itertuples():
        if r.method in OPT["references"]:
            continue
        j = roles[r.attack]
        i = state["ids"][j]
        flag = saved[r.method + "_flag"]
        pos = state["success"][j]
        wrong = y[i] != state["label"][i]
        require(
            (
                len(i),
                pos.sum(),
                wrong.sum(),
                flag[i].sum(),
                flag[i][wrong].sum(),
                flag[j][pos].sum(),
            )
            == (r.n, r.pos, r.wrong, r.fp, r.wrong_fp, r.tp),
            r.method,
        )
        gt = np.r_[np.zeros(len(i)), np.ones(r.pos)]
        zz = np.r_[saved[r.method][i], saved[r.method][j][pos]]
        fpr, tpr, _ = roc_curve(gt, zz, drop_intermediate=False)
        np.testing.assert_allclose(
            [r.auc, r.tpr5, r.tpr, r.fpr],
            [
                roc_auc_score(gt, zz),
                100 * tpr[fpr <= OPT["alpha"]].max(),
                100 * r.tp / r.pos,
                100 * r.fp / r.n,
            ],
            atol=1e-8,
        )
    for r in extra.itertuples():
        if r.method in saved:
            alarm = saved[r.method + "_flag"][roles["external"]]
            require((len(alarm), alarm.sum()) == (r.n, r.fp), r.method)
    for file, value in read_json(DEST / "sources.json").items():
        require(value == sha(ROOT / OPT["baseline"] / file), file)
    # Match within the same evaluation fold, without replacing clean controls.
    scale = np.column_stack(
        (
            margin / DIAG["max_margin_gap"],
            np.log(saved["feature_mse"]) / np.log(DIAG["max_mse_ratio"]),
        )
    )
    rng = np.random.default_rng(DIAG["check_seed"])
    match = []
    for tag in OPT["conditions"]:
        j = roles[tag]
        ids = state["ids"][j]
        query = raw[j][state["success"][j]]
        pairs = []
        for f in range(3):
            clean = ids[state["fold"][ids] == f]
            tree = cKDTree(scale[clean])
            taken = set()
            for a in rng.permutation(query[state["fold"][query] == f]):
                choices = [
                    clean[t]
                    for t in tree.query_ball_point(scale[a], 1, p=np.inf)
                    if clean[t] not in taken and clean[t] != state["ids"][a]
                ]
                if choices:
                    chosen = min(choices, key=lambda t: np.linalg.norm(scale[t] - scale[a]))
                    taken.add(chosen)
                    pairs.append((a, chosen))
        delta = np.array([saved["direction"][a] - saved["direction"][t] for a, t in pairs])
        match.append(
            dict(
                attack=tag,
                success=len(query),
                pairs=len(delta),
                larger=int((delta > 0).sum()),
                median=np.median(delta) if len(delta) else None,
            )
        )
    print(pd.DataFrame(match).to_string(index=False))
    pd.DataFrame(match).to_csv(DEST / "matched.csv", index=False)
    print("Verified", len(tests), "rows including", len(OPT["references"]), "reference methods.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        audit()
