"""Recompute score columns and ROC/threshold counts independently of report83."""
import csv

from common83 import (P, OUT, HERE, S, BRANCHES, digest, np, check, read, write)
from report83 import collect
from paths83 import SCORES
from sklearn.metrics import roc_auc_score, roc_curve


def table(name):
    with (OUT / name).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    cuts, groups = collect()
    for source in ("report.json", "diagnostics.json"):
        record = read(OUT / source)
        for k, sha in record["files"].items():
            check(digest(OUT / k) == sha, k)
    with np.load(OUT / "source.npz", allow_pickle=False) as a:
        cm = a["cal17_values"]
        assert len(cm) == 409
        np.testing.assert_array_equal(np.partition(cm, 389, axis=0)[389], cuts)
    for key, row in groups.items():
        e, measurements = row["errors"], row["values"]
        diff = e[:, 1:, 1:] - e[:, :1, 1:]
        for name, expected in [("gap", diff[:, 0].mean(1)), ("first", diff[:, 0, 0]),
                               ("last", diff[:, 0, -1]), ("initial", e[:, 0, 0]),
                               ("pca", diff[:, 1].mean(1)), ("random_mean", diff[:, 2:].mean((1, 2))),
                               ("relative", diff[:, 0].sum(1) / (e[:, 0, :1] - e[:, 0, 1:]).sum(1))]:
            np.testing.assert_allclose(measurements[:, SCORES.index(name)], expected, atol=1.e-12)
        check(e.shape[1] == len(BRANCHES) and np.all(np.diff(e, axis=2) < 1.e-12), key)
    normal = groups["normal"]["values"]
    detail = table("metrics.csv")
    distinct = set()
    for r in detail:
        j = SCORES.index(r["method"])
        tag = r["attack"] if r["source"] == "resnet18" else r["source"] + "__" + r["attack"]
        distinct.add((tag, j))
        x, y = normal[:, j], groups[tag]["values"][:, j]
        target = np.r_[np.zeros(len(x)), np.ones(len(y))]
        value = np.r_[x, y]
        fpr, tpr, _ = roc_curve(target, value, drop_intermediate=False)
        expected = [roc_auc_score(target, value), max(tpr[fpr <= S["alpha"]]),
                    np.mean(x > cuts[j]), np.mean(y > cuts[j])]
        np.testing.assert_allclose([float(r[k]) for k in ("auroc", "tpr5", "fixed_fpr", "fixed_tpr")],
                                   expected, rtol=0, atol=1.e-12)
        assert int(r["n"]) == len(y) and int(r["fp5"]) == 40 and int(r["tp5"]) == round(expected[1]*len(y))
    assert len(detail) == len(distinct) == 20 * len(SCORES)
    summary = table("summary.csv")
    for r in summary:
        j = SCORES.index(r["method"])
        tags = {"eight": None, "six": ["fgsm", "pgd", "autoattack"],
                "primary": ["pgd_8", "autoattack_8", "cw", "deepfool"]}[r["conditions"]]
        sub = [d for d in detail if d["source"] == r["source"] and d["method"] == r["method"] and
               (tags is None or any(d["attack"].startswith(k) for k in tags))]
        assert len(sub) == int(r["count"]) and sum(int(d["n"]) for d in sub) == int(r["n"])
        for k in ("auroc", "tpr5", "fixed_tpr", "fixed_fpr"):
            np.testing.assert_allclose(float(r[k]), np.mean([float(d[k]) for d in sub]))
        np.testing.assert_allclose(float(r["external_fpr"]), (groups["external"]["values"][:, j] > cuts[j]).mean())
    for r in table("intervals.csv"):
        cmp = {d["method"]: float(d["tpr5"]) for d in summary
               if d["source"] == r["source"] and d["conditions"] == r["conditions"]}
        cmp["none"] = 0.
        cmp["random_individual_average"] = np.mean([cmp[b] for b in BRANCHES[3:]])
        np.testing.assert_allclose(float(r["observed"]), cmp["gap"] - cmp[r["subtract"]], atol=1e-13)
    stats = read(OUT / "evaluation.json")["groups"]
    audit = dict(metrics=len(detail), summary=len(summary), intervals=len(table("intervals.csv")),
                 n=sum(x["n"] for x in stats.values()), max_residual=max(x["max_residual"] for x in stats.values()),
                 minimum=min(x["min_feature"] for x in stats.values()), max_passes=max(x["max_passes"] for x in stats.values()),
                 increases=sum(x["increases"] for x in stats.values()),
                 max_signed_delta=max(x["delta_signed"] or 0 for x in stats.values()),
                 code=digest(HERE / "audit83.py"), report=digest(OUT / "report.json"),
                 diagnostics=digest(OUT / "diagnostics.json"))
    print(audit)
    write(OUT / "audit.json", audit)


if __name__ == "__main__":
    main()
