"""Identical cohorts for every ablation, thresholds fixed or compared at equal false alarms."""
from common83 import (HERE, OUT, P, S, RANDOM, digest, read, write, np, check, indices,
                      save, old)
from paths83 import SCORES
from calibrate83 import frozen
from report82 import auc, panels, summary_groups


def collect():
    _, _, cuts = frozen()
    info = read(OUT / "evaluation.json")
    check(info["lock"] == digest(OUT / "lock.json") and
          info["code"] == digest(HERE / "evaluate83.py"), "evaluation")
    packs = {}
    for tag, rec in info["groups"].items():
        path = OUT / "scores" / (tag + ".npz")
        check(digest(path) == rec["sha"], tag)
        with np.load(path, allow_pickle=False) as r:
            packs[tag] = dict(r)
        check(len(packs[tag]["ids"]) == rec["n"], tag)
    return cuts, packs


def compare(cuts, packs):
    neg = packs["normal"]
    v = neg["values"]
    idx = {s: j for j, s in enumerate(neg["ids"])}
    limits = indices(v, S["alpha"])
    wrong = neg["label"] != neg["pred"]
    check(int(wrong.sum()) == 27, "natural")
    normal, detail, summary, paired = [], [], [], []
    for j, method in enumerate(SCORES):
        for key in ["normal", "external", *P["controls"]]:
            p = packs[key]
            miss = p["label"] != p["pred"]
            groups = {"all": np.ones(len(miss), bool), "wrong": miss, "correct": ~miss}
            if key in ("normal", "external"):
                for label in np.unique(p["label"]):
                    groups["class_" + str(label)] = p["label"] == label
            for grp, valid in groups.items():
                x = p["values"][valid, j]
                if not len(x):
                    continue
                for rule, cut in [("cal17", cuts[j]), ("test_roc5", limits[j])]:
                    normal.append(dict(method=method, group=key, subset=grp, rule=rule, n=len(x),
                                       fp=int(sum(x > cut)), fpr=np.mean(x > cut), cut=cut,
                                       median=np.median(x), p95=np.percentile(x, 95)))
        for src, tag, key in panels():
            d = packs[key]
            orig = np.array([idx[i] for i in d["ids"]])
            np.testing.assert_array_equal(neg["label"][orig], d["label"])
            np.testing.assert_array_equal(neg["scene"][orig], d["scene"])
            check(not wrong[orig].any() and np.all(d["label"] != d["pred"]), key)
            x, y = v[:, j], d["values"][:, j]
            hit, fixed = y > limits[j], y > cuts[j]
            detail.append(dict(source=src, attack=tag, method=method, n=len(y), auroc=auc(x, y),
                               tpr5=hit.mean(), tp5=hit.sum(), fp5=sum(x > limits[j]), cut5=limits[j],
                               fixed_tpr=fixed.mean(), fixed_tp=fixed.sum(), fixed_fpr=np.mean(x > cuts[j]),
                               fixed_fp=sum(x > cuts[j]), fixed_cut=cuts[j], n_normal=len(x)))
            paired.append(dict(source=src, attack=tag, method=method, n=len(y),
                               raised=int(sum(y > x[orig])), fraction_raised=np.mean(y > x[orig]),
                               median_delta=np.median(y - x[orig]), auc_vs_natural=auc(x[wrong], y),
                               auc_vs_correct=auc(x[~wrong], y), median_normal=np.median(x[orig]),
                               median_attack=np.median(y)))
        for src, group, tags in summary_groups():
            rows = [r for r in detail if r["method"] == method and r["source"] == src and r["attack"] in tags]
            check(len(rows) == len(tags), group)
            summary.append(dict(method=method, source=src, conditions=group,
                                n=sum(r["n"] for r in rows), count=len(rows),
                                **{k: np.mean([r[k] for r in rows]) for k in ("auroc", "tpr5", "fixed_tpr")},
                                fixed_fpr=rows[0]["fixed_fpr"],
                                natural_fp=int((v[wrong, j] > cuts[j]).sum()),
                                external_fpr=np.mean(packs["external"]["values"][:, j] > cuts[j])))
    save("summary.csv", summary)
    save("metrics.csv", detail)
    save("normal.csv", normal)
    save("paired.csv", paired)
    for row in summary:
        if row["conditions"] == "eight" or (row["conditions"] == "six" and
                                             row["method"] in ("gap", "initial", "pca", "md_signed")):
            print(row["method"], row["source"], row["n"],
                  *[round(100 * row[k], 2) for k in ("auroc", "tpr5", "fixed_fpr", "fixed_tpr", "external_fpr")])


def bootstrap(packs):
    from intervals82 import estimates, resample
    spec = P["bootstrap"]
    cohorts = {k: d for k, d in packs.items() if k not in P["controls"]}
    w = resample(cohorts, spec["repeats"], spec["seed"])
    weights = {k: np.vstack([np.ones_like(a[0]), a]) for k, a in w.items()}
    targets = ("gap", "initial", "ridge", "first", "last", "pca", "random_mean", *RANDOM, "md_signed")
    vec = {m: estimates(cohorts, weights, SCORES.index(m)) for m in targets}
    out = []
    for src, group, _ in summary_groups():
        def get(key):
            return vec[key][src, group]
        for label in ("none", *targets[1:], "random_individual_average"):
            z = get("gap")
            if label == "random_individual_average":
                z = z - np.mean([get(k) for k in RANDOM], 0)
            elif label != "none":
                z = z - get(label)
            low, high = np.percentile(z[1:], [2.5, 97.5])
            out.append(dict(source=src, conditions=group, metric="tpr5", method="gap", subtract=label,
                            observed=z[0], low=low, high=high, repeats=spec["repeats"]))
            if group == "eight":
                print(label, np.round(100 * np.array([z[0], low, high]), 2))
    save("intervals.csv", out)


def main():
    cuts, packs = collect()
    compare(cuts, packs)
    bootstrap(packs)
    files = ("summary.csv", "metrics.csv", "paired.csv", "normal.csv", "intervals.csv")
    write(OUT / "report.json", dict(files={name: digest(OUT / name) for name in files},
          evaluation=digest(OUT / "evaluation.json"), code=digest(HERE / "report83.py"),
          dependencies={name: digest(old.HERE / name) for name in ("intervals82.py", "report82.py")}))


if __name__ == "__main__":
    main()
