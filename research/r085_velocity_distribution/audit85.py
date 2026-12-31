"""Recompute counts, thresholds and ROC curves directly from the per-image readouts."""
import csv
from sklearn.metrics import roc_auc_score, roc_curve
from common85 import np, P, OUT, HERE, S, read, digest, check, write
from report85 import collect, SCORES
import shape85 as shape


def rows(folder,name):
    with (folder/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(folder, names, packs, cuts, limits, cal):
    np.testing.assert_array_equal(np.sort(cal,axis=0)[389],cuts)
    np.testing.assert_array_equal(np.sort(packs["normal"]["values"],axis=0)[-41],limits)
    for key,meta in read(folder/"report.json")["files"].items():
        check(digest(folder/key) == meta,key)
    for d in packs.values():
        check(len(np.unique(d["ids"])) == len(d["values"]), "cohort")
    normal = packs["normal"]
    detail, summary = rows(folder,"metrics.csv"), rows(folder,"summary.csv")
    seen = set()
    for r in detail:
        name, src = r["method"], r["source"]
        key = ("" if src == "resnet18" else src+"__") + r["attack"]
        seen.add((name, key))
        j = names.index(name)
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
    assert len(seen) == len(detail) == 20 * len(names)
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
    for r in rows(folder,"intervals.csv"):
        a, b, m = r["source"], r["conditions"], r["subtract"]
        x = scores[a, b, r["method"]] - (scores[a, b, m] if m else 0)
        np.testing.assert_allclose(x, float(r["observed"]), atol=1.e-13)
    return dict(metrics=len(detail), summary=len(summary), intervals=len(rows(folder,"intervals.csv")),
                report=digest(folder/"report.json"), groups=len(packs), n=sum(len(x["ids"]) for x in packs.values()))


def main():
    packs,cuts,limits = collect()
    for tag,x in packs.items():
        def column(k):
            return x["values"][:,SCORES.index(k)]
        for key in ("transport","marginal","gaussian","gaussian_total"):
            np.testing.assert_allclose(column(key),x[key].mean(1))
        np.testing.assert_allclose(column("relative"), column("transport")/column("marginal"))
        np.testing.assert_allclose(column("scaled_mse"), column("flow")/column("expected_mse"))
        np.testing.assert_allclose(column("scaled_cosine"),column("cosine")/column("expected_cosine"))
        for k, name in (("anti","transport"),("one","single"),("ind","independent")):
            np.testing.assert_array_equal(x[k][:,0],column(name))
    with np.load(OUT/"source.npz",allow_pickle=False) as z:
        a = verify(OUT,SCORES,packs,cuts,limits,z["cal17_values"])
    y,t,h = shape.collect()
    for key in packs:
        for name in ("transport","marginal","gaussian"):
            np.testing.assert_allclose(packs[key]["values"][:,SCORES.index(name)],
                                       y[key]["values"][:,shape.NAMES.index(name)])
    with np.load(shape.DEST/"shape.npz",allow_pickle=False) as z:
        b = verify(shape.DEST,shape.NAMES,y,t,h,z["cal"])
    print(a,b)
    write(OUT/"audit.json",dict(primary=a,shape=b,code=digest(HERE/"audit85.py")))


if __name__ == "__main__":
    main()
