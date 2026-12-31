"""Independent arithmetic check and offline diagnosis. Never updates a score or cutoff."""
import csv

from common80 import (P, D, K, OUT, C, inventory, load, read, write, check, digest, np)
from eval80 import locked, save_csv
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve, roc_auc_score


def compare_metrics(scores):
    with (OUT / "direct.csv").open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    index = {(r["name"], r["attack"]): r for r in table}
    check(len(index) == len(table) == len(scores["names"]) * len(P["direct"]), "count")
    for (method, tag), row in index.items():
        col = scores["names"].tolist().index(method)
        neg, pos = scores["normal"][:, col], scores[tag][:, col]
        x = np.r_[neg, pos]
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        fpr, tpr, _ = roc_curve(y, x, drop_intermediate=False)
        threshold = scores["cuts"][col]
        vals = (roc_auc_score(y, x), tpr[fpr <= P["alpha"]].max(),
                np.mean(neg > threshold), np.mean(pos > threshold))
        expect = [float(row[c]) for c in ("auroc", "tpr5", "fixed_fpr", "fixed_tpr")]
        np.testing.assert_allclose(vals, expect, atol=1e-12, rtol=0)
    return len(table)


def separate_contributions(x, params):
    # Independent computation. The variance across channel contributions gives
    # the exact random split expectation without subtracting two large norms.
    v = x[:, :, None] * params["weight"].T
    vc = v - v.mean(2, keepdims=True)
    den = (K - 1) * D * vc.var(axis=1, ddof=1).sum(1)
    return den


def replay(x, params, key):
    ids = params[key]
    z = []
    for k in range(K):
        cols = np.flatnonzero(ids == k)
        check(len(cols) == D // K, "group size")
        z.append(K * x[:, cols] @ params["weight"].T[cols] + params["bias"])
    z = np.stack(z)
    full = x @ params["weight"].T + params["bias"]
    np.testing.assert_allclose(z.mean(axis=0), full, rtol=0, atol=1e-10)
    e = z - full
    # The sum of squared pairwise differences divided by C is the centered energy.
    raw = e.var(axis=2).mean(axis=0) * C
    return raw, z.argmax(2)


def main():
    params = locked()
    audit = read(OUT / "evaluation.json")
    check(audit["scores"] == digest(OUT / "scores.npz"), "score hash")
    check(audit["lock"] == digest(OUT / "lock.json"), "lock hash")
    with np.load(OUT / "scores.npz", allow_pickle=False) as data:
        s = dict(data)
    inv = inventory()
    nrows = compare_metrics(s)
    result = []
    names = s["names"].tolist()
    rows = np.full(1 + int(s["normal_ids"].max()), -1, dtype=int)
    rows[s["normal_ids"]] = np.arange(len(s["normal_ids"]))
    for tag in ["normal", "external", *P["direct"]]:
        pack = load(tag, inv, evaluation=True)
        lut = {ix: k for k, ix in enumerate(pack["ids"])}
        loc = [lut[ix] for ix in s[tag + "_ids"]]
        x = pack["deep"][loc].astype(float)
        pred, label = s[tag + "_pred"], s[tag + "_label"]
        np.testing.assert_array_equal(pack["pred"][loc], pred)
        den = np.concatenate([separate_contributions(v, params) for v in np.array_split(x, 12)])
        np.testing.assert_allclose(den, s[tag][:, names.index("random_expected")], rtol=1e-10)
        for key in ["class_means", *[f"{m}_{seed}" for m in ("learned", "random") for seed in P["seeds"]]]:
            raw, votes = replay(x, params, key)
            np.testing.assert_allclose(raw / den, s[tag][:, names.index(key)], rtol=1e-10)
            if not key.startswith("learned"):
                continue
            col = names.index(key.replace("learned", "unscaled"))
            np.testing.assert_allclose(raw, s[tag][:, col], rtol=1e-10)
            row = dict(tag=tag, method=key, n=len(x),
                       all_follow=int((votes == pred).all(0).sum()),
                       all_follow_ratio=float((votes == pred).all(0).mean()),
                       all_correct=int((votes == label).all(0).sum()),
                       rho_energy=float(spearmanr(raw, np.square(x).sum(1)).statistic))
            for f in ("unscaled", "random_expected", "learned"):
                m = names.index(f if f == "random_expected" else key.replace("learned", f))
                ratio = None
                if tag in P["direct"]:
                    linked = rows[s[tag + "_ids"]]
                    check(linked.min() >= 0, "paired ids")
                    ratio = float(np.median(s[tag][:, m] / s["normal"][linked, m]))
                row["paired_median_" + f] = ratio
            result.append(row)
        r = result[-len(P["seeds"]):]
        stats = {k: round(np.mean([v[k] for v in r]), 5) for k in r[0]
                 if k not in ("tag", "method") and r[0][k] is not None}
        print(tag, stats)
    save_csv("diagnosis.csv", result)
    write(OUT / "audit.json", dict(verified_metrics=nrows,
          digest=digest(OUT / "scores.npz"), audit=digest(OUT / "evaluation.json")))
    print(nrows, "metric rows verified")


if __name__ == "__main__":
    main()
