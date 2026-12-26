"""Independent numeric checks on geometry, tabulated operating points, and cached source IDs."""

import sys
import numpy as np
import pandas as pd
import torch
import sklearn
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from source055 import HERE, OUT, P, TAGS, require, digest, write, read
from report055 import KEY, V, REPORT, measure, load_validation, align, save, readouts
from screen055 import threshold, metrics
from transfer055 import T, M, B, pair
from validate055 import fpath


def independent_score(left, right, ratio):
    # Uniform pairwise log-odds gaps. Bisection on scores, independent of segment().
    a = left.astype(float)
    b = right.astype(float) * ratio
    n, k = a.shape
    y = a.argmax(1)
    v = a - b
    e = ((v[:, :, None] - v[:, None, :]) ** 2).mean((1, 2)) / 2
    left = np.zeros(n)
    right = np.ones(n)
    rows = np.arange(n)
    for _ in range(60):
        t = (left + right) * 0.5
        u = a + (b - a) * t[:, None]
        initial = u[rows, y]
        wins = initial >= u.max(1)
        left = np.where(wins, t, left)
        right = np.where(wins, right, t)
    return e / np.maximum(right, 1e-12)


def check_report():
    table = pd.read_csv(REPORT / "methods.csv")
    counts = pd.read_csv(REPORT / "counts.csv")
    summary = pd.read_csv(REPORT / "summary.csv")
    audit = []
    verified = 0
    samples = 0
    for m, auxs in V["pairs"].items():
        data = load_validation(m)
        n = data["normal"]
        for tag, a in data.items():
            doc = read(fpath(m, tag).with_suffix(".json"))
            require(len(a["ids"]) == doc["n"], "file length")
        for b in auxs:
            raw, scale = measure(data, m, b)
            expected = np.std(data["fit"][m].astype(float), axis=1)
            other = np.std(data["fit"][b].astype(float), axis=1)
            require(np.isclose(scale, np.linalg.norm(expected) / np.linalg.norm(other)), "scale")
            for tag, out in raw.items():
                a = data[tag]
                independent = independent_score(a[m], a[b], scale)
                np.testing.assert_allclose(independent, out[KEY], rtol=1e-7, atol=1e-9)
                samples += len(independent)
            sel = table[(table.main == m) & (table.aux == b)]
            for row in sel.itertuples():
                a = data[row.tag]
                v = raw[row.tag][row.method][a["success"]]
                neg = raw["normal"][row.method][align(n, a)]
                y = np.r_[np.zeros(len(neg)), np.ones(len(v))]
                cal = np.sort(raw["cal"][row.method])
                q = cal[int(np.ceil((len(cal) + 1) * (1 - row.alpha))) - 1]
                np.testing.assert_allclose(
                    [
                        roc_auc_score(y, np.r_[neg, v]),
                        q,
                        (v > q).mean(),
                        (raw["normal"][row.method] > q).mean(),
                        (raw["external"][row.method] > q).mean(),
                    ],
                    [row.auc, row.cut, row.tpr, row.normal, row.external],
                    rtol=1e-9,
                    atol=1e-12,
                )
                require(len(v) == row.n and (v > q).sum() == row.tp, row.method)
                verified += 1
            for row in summary[(summary.main == m) & (summary.aux == b)].itertuples():
                ix = sel[(sel.alpha == row.alpha) & (sel.method == row.method)]
                require(len(ix) == len(TAGS) and set(ix.tag) == set(TAGS), "duplicate rows")
                require(
                    np.isclose(row.tpr, ix.tpr.mean()) and np.isclose(row.auc, ix.auc.mean()),
                    "mean",
                )
            s = counts[(counts.main == m) & (counts.aux == b) & counts.tag.isin(TAGS)]
            require((s.n == s.detected + s.main_miss_accepted).all(), "misses")
            require((s.n == s.aux_correct + s.same_wrong + s.other_wrong).all(), "categories")
            require(
                (
                    s.detected
                    == s.aux_correct_detected + s.same_wrong_detected + s.other_wrong_detected
                ).all(),
                "hits",
            )
            # Raw PID metric 1 can saturate at one. Compare it separately to its log transform.
            pid = {
                t: dict(
                    metric1=1
                    - softmax(a[b].astype(float), axis=1)[np.arange(len(a["pred"])), a["pred"]]
                )
                for t, a in data.items()
            }
            df, _ = metrics(pid, data)
            audit.append(df.assign(main=m, aux=b))
    require(verified == len(table), "unverified results")
    save("pid_exact", pd.concat(audit, ignore_index=True))
    return verified, samples


def check_transfer():
    data = load_validation(M)
    raw, ratio = measure(data, M, B)
    n = data["normal"]
    cols = pd.read_csv(REPORT / "transfer.csv")
    seen = 0
    for source in T["sources"]:
        for t in TAGS:
            a = pair(source, t)
            ids = align(n, a)
            normal = n[M][ids].argmax(1) == a["label"]
            hit = a[M].argmax(1) != a["label"]
            rows = normal & hit & a["success"]
            agree = rows & (a[M].argmax(1) == a[B].argmax(1))
            out = readouts(a[M], a[B], ratio)
            for k in T["methods"]:
                mask = out[k] > threshold(raw["cal"][k])
                record = cols[(cols.source == source) & (cols.tag == t) & (cols.method == k)]
                require(len(record) == 1, (source, t, k))
                actual = record[["n", "tp", "same", "same_tp"]].to_numpy()[0]
                np.testing.assert_array_equal(
                    actual, [rows.sum(), mask[rows].sum(), agree.sum(), mask[agree].sum()]
                )
                seen += 1
    return seen


def check_reverse():
    from swap055 import S, load

    data = load_validation(M)
    _, scale = measure(data, M, B)
    normal = data["cal"]
    cal = data["normal"]
    cut = threshold(independent_score(cal[M], cal[B], scale))
    counts = pd.read_csv(REPORT / "reverse.csv")
    counts = counts[counts.method == KEY]
    transferred = pd.read_csv(REPORT / "reverse_transfer.csv")
    for src in [M, *S["transfer_sources"]]:
        for t in TAGS if src == M else TAGS[:6]:
            a = load(src, t)
            use = a["success"].copy()
            y = a["label"]
            use &= (a[M].argmax(1) != y) & (normal["pred"][align(normal, a)] == y)
            scores = independent_score(a[M], a[B], scale)
            if src == M:
                row = counts[counts.tag == t]
            else:
                row = transferred[
                    (transferred.source == src)
                    & (transferred.tag == t)
                    & (transferred.method == KEY)
                ]
            require(len(row) == 1, (src, t))
            np.testing.assert_array_equal(
                row[["n", "tp"]].to_numpy()[0], [use.sum(), (scores[use] > cut).sum()]
            )
    for key, a in [("normal", normal), ("external", load(M, "external"))]:
        rate = np.mean(independent_score(a[M], a[B], scale) > cut)
        np.testing.assert_allclose(counts[key], rate)
    return len(counts) + len(transferred[transferred.method == KEY])


def run():
    n, count = check_report()
    transfer = check_transfer()
    reverse = check_reverse()
    paths = [
        *HERE.glob("*.py"),
        *HERE.glob("*.yaml"),
        *OUT.rglob("*.npz"),
        *OUT.rglob("*.csv"),
        *OUT.rglob("*.json"),
        *(OUT / "figures").glob("*.png"),
    ]
    info = dict(
        base=P["base"],
        input_manifest=P["manifest"],
        weights=V["weights"],
        operating_points=n,
        geometry_rows=count,
        transfer_rows=transfer,
        reverse_rows=reverse,
        python=sys.version.split()[0],
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    print(info)
    source = {
        str(f.relative_to(HERE.parents[1]).as_posix()): digest(f)
        for f in sorted(paths)
        if f.name != "audit.json"
    }
    write(REPORT / "audit.json", dict(**info, sha256=source))


if __name__ == "__main__":
    run()
