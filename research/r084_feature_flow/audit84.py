"""Independent numerical and cohort checks. No fitting or decision changes."""
import csv

from common84 import (OUT, HERE, S, TIMES, check, digest, np, read, write)
from report84 import collect
from score84 import SCORES
from sklearn.metrics import roc_auc_score, roc_curve


def rows(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    packs, cuts, limits = collect()
    for file in ("report.json", "diagnostics.json"):
        for k, sha in read(OUT / file)["files"].items():
            check(digest(OUT / k) == sha, k)
    with np.load(OUT / "source.npz", allow_pickle=False) as a:
        vals = a["cal17_values"]
        check(len(vals) == 409, "calibration size")
        np.testing.assert_array_equal(np.partition(vals, 389, axis=0)[389], cuts)
    for key, d in packs.items():
        vals, mse, cos = d["values"], d["mse"], d["cos"]
        def col(name):
            return vals[:, SCORES.index(name)]
        np.testing.assert_allclose(mse, d["mag"] + d["ang"], atol=1e-12)
        np.testing.assert_allclose(mse.mean(1), col("mean_error") + col("spread"))
        np.testing.assert_allclose(mse.mean(1), col("flow"))
        np.testing.assert_allclose(cos.mean(1), col("cosine"))
        np.testing.assert_allclose((mse[:, 0]+mse[:, -1])/2, col("endpoint_avg"))
        np.testing.assert_allclose((cos[:, 0]+cos[:, -1])/2, col("endpoint_cosine"))
        np.testing.assert_allclose((2*col("endpoint_avg")+3*col("internal")) / 5, col("flow"))
        check(len(set(d["ids"])) == len(vals), key)
    normal = packs["normal"]
    detail, summary = rows("metrics.csv"), rows("summary.csv")
    seen = set()
    for r in detail:
        name, src = r["method"], r["source"]
        key = ("" if src == "resnet18" else src+"__") + r["attack"]
        seen.add((name, key))
        j = SCORES.index(name)
        x = normal["values"][:, j]
        y = packs[key]["values"][:, j]
        v = np.r_[x, y]
        t = np.r_[np.zeros(len(x)), np.ones(len(y))]
        fpr, tpr, _ = roc_curve(t, v, drop_intermediate=False)
        best = max(tpr[fpr <= S["alpha"]])
        expected = [roc_auc_score(t, v), best, np.mean(x > cuts[j]), np.mean(y > cuts[j])]
        np.testing.assert_allclose([float(r[k]) for k in ("auroc", "tpr5", "fixed_fpr", "fixed_tpr")],
                                   expected, rtol=0, atol=1e-12)
        assert int(r["n"]) == len(y) and int(r["fp5"]) == 40 and int(r["tp5"]) == round(best*len(y))
    assert len(seen) == len(detail) == 20 * len(SCORES)
    scores = {}
    for r in summary:
        cond = r["conditions"]
        tags = {"eight": None, "primary": ["pgd_8", "autoattack_8", "cw", "deepfool"],
                "six": ["fgsm", "pgd", "autoattack"]}[cond]
        sub = [d for d in detail if d["source"] == r["source"] and d["method"] == r["method"] and
               (tags is None or any(d["attack"].startswith(k) for k in tags))]
        assert len(sub)==int(r["count"]) and sum(int(z["n"]) for z in sub) == int(r["n"])
        for k in ("auroc", "tpr5", "fixed_tpr", "fixed_fpr", "auc_vs_natural"):
            np.testing.assert_allclose(float(r[k]), np.mean([float(d[k]) for d in sub]))
        scores[r["source"], cond, r["method"]] = float(r["tpr5"])
    for r in rows("intervals.csv"):
        a, b, m = r["source"], r["conditions"], r["subtract"]
        x = scores[a, b, r["method"]] - (scores[a, b, m] if m else 0)
        np.testing.assert_allclose(x, float(r["observed"]), atol=1.e-13)
    info = read(OUT / "evaluation.json")["groups"]
    audit = dict(metrics=len(detail), summary=len(summary), intervals=len(rows("intervals.csv")),
                 groups=len(info), n=sum(r["n"] for r in info.values()),
                 max_transfer_error=max((r["max_signed_error"] or 0) for r in info.values()),
                 code=digest(HERE / "audit84.py"), report=digest(OUT / "report.json"),
                 diagnose=digest(OUT / "diagnostics.json"))
    write(OUT / "audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
