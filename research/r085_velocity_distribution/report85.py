"""Report by condition, source and clean group. Same operating points as r084."""
from common85 import base, np, check, P, HERE, OUT, S, read, write, digest, indices, save
from score85 import SCORES
from calibrate85 import frozen
from report82 import panels, summary_groups, auc
from intervals82 import estimates, resample

CONTROLS = base.CONTROLS


def collect():
    _, cuts = frozen()
    meta = read(OUT/"evaluation.json")
    check(meta["lock"] == digest(OUT/"lock.json") and
          meta["reference"] == digest(base.OUT/"evaluation.json") and
          meta["code"] == digest(HERE/"evaluate85.py"), "invalid evaluation")
    data = {}
    for tag, info in meta["groups"].items():
        path = OUT/"scores"/(tag+".npz")
        check(info["sha"] == digest(path), tag)
        with np.load(path, allow_pickle=False) as f:
            data[tag] = dict(f)
        check(len(data[tag]["ids"]) == info["n"], tag)
    return data, cuts, indices(data["normal"]["values"], S["alpha"])


def clean_metrics(packs, cuts, limits, names, save):
    records = []
    for group in ("normal", "external", *CONTROLS):
        p = packs[group]
        wrong = p["pred"] != p["label"]
        subsets = {"all": np.ones_like(wrong), "correct": ~wrong, "wrong": wrong}
        if group in ("normal", "external"):
            subsets.update({"class_" + str(c): p["label"] == c for c in np.unique(p["label"])})
        for name, sub in subsets.items():
            if not sub.any():
                continue
            v = p["values"][sub]
            fixed, matched = (v > cuts).sum(0), (v > limits).sum(0)
            lo, med, hi = np.percentile(v, [5, 50, 95], axis=0)
            for j, method in enumerate(names):
                records.append(dict(group=group, subset=name, method=method, n=len(v), median=med[j],
                                    p05=lo[j], p95=hi[j], cal17=cuts[j], fixed_fp=fixed[j],
                                    fixed_fpr=fixed[j]/len(v), cut5=limits[j], fp5=matched[j],
                                    fpr_at_test_cut=matched[j]/len(v)))
    save("normal.csv", records)


def paired(packs, limits, names, save):
    result = []
    clean = packs["normal"]
    idx = {k: i for i, k in enumerate(clean["ids"])}
    for src, attack, key in panels():
        data = packs[key]
        ii = np.array([idx[k] for k in data["ids"]])
        for field in ("scene", "label"):
            np.testing.assert_array_equal(clean[field][ii], data[field])
        check(np.all(clean["pred"][ii] == data["label"]) and np.all(data["label"] != data["pred"]), key)
        original = clean["values"][ii]
        affected = data["values"]
        for j, name in enumerate(names):
            a, b = original[:, j], affected[:, j]
            result.append(dict(source=src, attack=attack, method=name, n=len(a),
                               raised=int(sum(b > a)), median_difference=np.median(b - a),
                               median_normal=np.median(a), median_attack=np.median(b),
                               flagged_only_after=int(sum((a <= limits[j]) & (b > limits[j])))))
    save("paired.csv", result)


def metrics(packs, cuts, limits, names, save, primary):
    v = packs["normal"]["values"]
    ext = packs["external"]["values"]
    wrong = packs["normal"]["pred"] != packs["normal"]["label"]
    check(int(wrong.sum()) == 27, "natural errors")
    stats, summary = {}, []
    for source, attack, key in panels():
        val = packs[key]["values"]
        for j, method in enumerate(names):
            y, x = val[:, j], v[:, j]
            hit, fixed = y > limits[j], y > cuts[j]
            stats[source, attack, method] = dict(
                source=source, attack=attack, method=method, n=len(y), n_normal=len(x),
                auroc=auc(x, y), auc_vs_natural=auc(x[wrong], y), tpr5=hit.mean(),
                tp5=hit.sum(), fp5=int(sum(x > limits[j])), cut5=limits[j],
                fixed_tpr=fixed.mean(), fixed_tp=fixed.sum(), fixed_fpr=np.mean(x > cuts[j]),
                fixed_fp=int(sum(x > cuts[j])), fixed_cut=cuts[j])
    for source, condition, tags in summary_groups():
        for j, method in enumerate(names):
            rows = [stats[source, tag, method] for tag in tags]
            means = {k: np.mean([r[k] for r in rows]) for k in ("auroc", "tpr5", "fixed_tpr", "auc_vs_natural")}
            row = dict(source=source, conditions=condition, method=method, n=sum(r["n"] for r in rows),
                       count=len(rows), **means, fixed_fpr=rows[0]["fixed_fpr"],
                       natural_fp=int(sum(v[wrong, j] > cuts[j])), external_fpr=np.mean(ext[:, j] > cuts[j]))
            summary.append(row)
            if condition in ("eight","six") and method in primary:
                print(source, condition, method, row["n"], *[round(row[k]*100, 2) for k in
                      ("auroc", "tpr5", "fixed_fpr", "fixed_tpr", "external_fpr")])
    save("summary.csv", summary)
    save("metrics.csv", list(stats.values()))


def boot(packs, b, names, save):
    sub = {k: a for k, a in packs.items() if k not in CONTROLS}
    w = resample(sub, b["repeats"], b["seed"])
    w = {k: np.vstack([np.ones_like(a[0]), a]) for k, a in w.items()}
    results, table = {}, []
    for key, comparators in b["compare"].items():
        for m in [key, *comparators]:
            if m not in results:
                results[m] = estimates(sub, w, names.index(m))
            for (source, group), y in results[key].items():
                d = y if key == m else y - results[m][source, group]
                low, high = np.percentile(d[1:], [2.5, 97.5])
                table.append(dict(source=source, conditions=group, method=key, subtract="" if m == key else m,
                                  observed=d[0], low=low, high=high, repeats=b["repeats"]))
                if group == "eight":
                    print(key, "vs", m if key != m else "zero", np.round(np.array([d[0], low, high])*100, 3))
    save("intervals.csv", table)


def report(packs, cuts, limits, names, writer, plan):
    clean_metrics(packs, cuts, limits, names, writer)
    paired(packs, limits, names, writer)
    metrics(packs, cuts, limits, names, writer, plan["bootstrap"]["compare"])
    boot(packs, plan["bootstrap"], names, writer)
    return ("normal.csv", "paired.csv", "metrics.csv", "summary.csv", "intervals.csv")


def main():
    files = report(*collect(), SCORES, save, P)
    write(OUT/"report.json", dict(evaluation=digest(OUT/"evaluation.json"),
          code=digest(HERE/"report85.py"), files={k:digest(OUT/k) for k in files}))


if __name__ == "__main__":
    main()
