"""Evaluate the frozen variants with disjoint fit, calibration and query scenes."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from extract import CONFIG, DEST, OPT, ROOT, NAME, read_json, require, sha
from common import split, threshold
from evaluate import auc, cut_for_roc, pct


def normalize(a):
    a = a - a.mean(1, keepdims=True)
    return a / np.maximum(a.std(1, keepdims=True), 1e-10)


def category(z, y, train):
    """Remove candidate c from all training examples regardless of their true label."""
    pred = z.argmax(1)
    result = {k: np.full(len(z), np.nan) for k in ("full", "masked", "masked_prob")}
    for c in range(z.shape[1]):
        ix = np.flatnonzero(pred == c)
        own = train[y[train] == c]
        masked = normalize(np.delete(z, c, axis=1))
        for key, x in [("full", normalize(z)), ("masked", masked)]:
            model = LedoitWolf().fit(x[own])
            result[key][ix] = model.mahalanobis(x[ix])
        clf = LogisticRegression(C=OPT["logistic_C"], max_iter=1000).fit(masked[train], y[train])
        require(np.array_equal(clf.classes_, np.arange(z.shape[1])), "missing class")
        result["masked_prob"][ix] = 1 - clf.predict_proba(masked[ix])[:, c]
    return result


def contribution(z, mid, deep, w, train):
    """Use a single normal ridge fit for both distance and directional tests."""
    x = StandardScaler().fit(mid[train]).transform(mid)
    model = Ridge(alpha=OPT["ridge"]).fit(x[train], deep[train])
    delta = deep - model.predict(x)
    shift = delta @ w.T
    i = np.arange(len(z))
    first, second = np.argsort(-z, axis=1, kind="stable")[:, :2].T
    gain = shift[i, first] - shift[i, second]
    scale = np.linalg.norm(delta, axis=1) * np.linalg.norm(w[first] - w[second], axis=1)
    return dict(
        feature_mse=(delta**2).mean(1),
        logit_mse=(shift**2).mean(1),
        class_gain=shift[i, first],
        margin_gain=gain,
        direction=gain / np.maximum(scale, 1e-12),
    )


def transformations(z, other):
    """Keep the original top class, allowing its strongest competitor to change."""
    first = z.argmax(1)

    def gap(x):
        candidate = np.arange(x.shape[-1])[None, None, :] == first[:, None, None]
        return (x * candidate).sum(-1) - np.where(candidate, -np.inf, x).max(-1)

    margin = gap(z[:, None, :])
    drops = margin - gap(other)
    k = OPT["shuffle"]["repeats"]
    require(drops.shape[1] == 2 * k + 1, "views")
    return dict(
        msp=1 - softmax(z, axis=1).max(1),
        low_margin=-margin[:, 0],
        smooth=drops[:, 0],
        shuffle=drops[:, 1 : k + 1].mean(1),
        random=drops[:, k + 1 :].mean(1),
    )


def evaluate(z, mid, deep, other, identity, roles):
    data = identity
    fold = data["fold"]
    n = roles["normal"].stop
    require(np.allclose(deep @ data["w"].T + data["bias"], z, atol=0.0001), "head")
    require(np.array_equal(data["pred"], z.argmax(1)), "order")
    clean = data["scene"][:n]
    parts = split(clean)
    for f, part in enumerate(parts):
        require((fold[part] == f).all(), "split")
        require(not np.intersect1d(clean[part], data["scene"][fold != f]).size, "scene leakage")
    calibration = {}
    fixed = transformations(z, other)
    scores, alerts, cuts = {}, {}, []
    for f in range(3):
        train, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
        ix = np.flatnonzero(fold == f)
        batch = {
            **fixed,
            **category(z, data["label"], train),
            **contribution(z, mid, deep, data["w"].astype(float), train),
        }
        for key, value in batch.items():
            calibration[f"{f}_{key}"] = value[cal]
            line = threshold(value[cal])
            scores.setdefault(key, np.full(len(z), np.nan))[ix] = value[ix]
            alerts.setdefault(key, np.zeros(len(z), bool))[ix] = value[ix] > line
            cuts.append(
                dict(
                    method=key,
                    fold=f,
                    fit=len(train),
                    calibration=len(cal),
                    evaluation=len(parts[f]),
                    threshold=line,
                )
            )
    np.savez(DEST / "calibration_scores.npz", **calibration)
    pd.DataFrame(cuts).to_csv(DEST / "calibration.csv", index=False)
    require(all(np.isfinite(s).all() for s in scores.values()), "invalid score")
    np.savez(DEST / "scores.npz", **scores, **{k + "_flag": v for k, v in alerts.items()})
    rows, extra = [], []
    for method, score in scores.items():
        alert = alerts[method]
        e = alert[roles["external"]]
        extra.append(dict(method=method, n=len(e), fp=e.sum(), fpr=pct(e)))
        for tag in OPT["conditions"]:
            j = roles[tag]
            ids = data["ids"][j]
            mask = data["success"][j]
            wrong = data["pred"][ids] != data["label"][ids]
            require(not (mask & wrong).any(), "natural error in positives")
            require((fold[ids] == fold[j]).all(), "pair assignment")
            a, b = score[ids], score[j][mask]
            hit, false = alert[j][mask], alert[ids]
            cut = cut_for_roc(a)
            rows.append(
                dict(
                    method=method,
                    attack=tag,
                    n=len(a),
                    pos=len(b),
                    wrong=wrong.sum(),
                    tp=hit.sum(),
                    fp=false.sum(),
                    wrong_fp=false[wrong].sum(),
                    tpr=pct(hit),
                    fpr=pct(false),
                    fpr_wrong=pct(false[wrong]),
                    auc=auc(a, b),
                    tpr5=pct(b > cut),
                    fpr5=pct(a > cut),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(extra)


def run():
    meta = read_json(DEST / "archive.json")
    require(
        meta["config"] == sha(CONFIG) and meta["identity"] == sha(DEST / "identity.npz"), "manifest"
    )
    require(meta["extraction"] == sha(Path(__file__).with_name("extract.py")), "extract version")
    identity = dict(np.load(DEST / "identity.npz"))
    blocks, roles = [], {}
    offset = 0
    for tag, record in meta["tags"].items():
        path = DEST / f"{tag}.npz"
        require(sha(path) == record["sha"], path)
        blocks.append(dict(np.load(path)))
        roles[tag] = slice(offset, offset + record["n"])
        offset += record["n"]
    data = {k: np.concatenate([a[k] for a in blocks]).astype(float) for k in blocks[0]}
    metrics, ext = evaluate(**data, identity=identity, roles=roles)
    ref = ROOT / OPT["baseline"]

    def attach(frame, name):
        saved = pd.read_csv(ref / name)
        rows = saved.loc[
            (saved.model == NAME) & saved.method.isin(OPT["references"]), frame.columns
        ]
        return pd.concat([frame, rows], ignore_index=True)

    result = attach(metrics, "metrics.csv")
    extra = attach(ext, "external.csv")
    require(not result.duplicated(["method", "attack"]).any(), "duplicate")
    require(result.groupby("method").size().eq(len(OPT["conditions"])).all(), "incomplete")
    require(
        result.groupby("attack")[["n", "pos", "wrong"]].nunique().eq(1).all().all(), "denominators"
    )
    require(set(OPT["references"] + OPT["primary"]) <= set(result.method), "methods")
    result.to_csv(DEST / "metrics.csv", index=False)
    extra.to_csv(DEST / "external.csv", index=False)
    summary = result.groupby("method")[["tpr", "auc", "tpr5"]].mean()
    clean = result[result.attack == OPT["conditions"][0]].set_index("method")
    table = summary.join(clean[["fpr", "fpr_wrong"]]).join(
        extra.set_index("method").fpr.rename("external")
    )
    print(table.round(4).to_string())
    table.to_csv(DEST / "summary.csv")
    audit = {key: sha(ref / key) for key in ("metrics.csv", "external.csv")}
    (DEST / "sources.json").write_text(json.dumps(audit, indent=2), "utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
