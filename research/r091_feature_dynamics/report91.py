"""Shared assessment for locked single-image scores. No fitting or choice of time."""
from inputs91 import (OUT, P, S, CONTROLS, np, check, read, save, indices, panels, summary_groups,
                      load_scores, auc)
from intervals82 import resample, estimates


def tabulate(dest, lock, groups):
    x = groups["normal"]
    err = x["label"] != x["pred"]
    check(len(x["label"]) == 818 and err.sum() == 27, "negative denominator")
    names = lock["methods"]
    fixed = np.array(lock["cuts"])
    matched = indices(x["values"], S["alpha"])
    reports, aggregate, normal = [], [], []
    for j, m in enumerate(names):
        v = x["values"][:, j]
        base = dict(method=m, fixed_fpr=(v > fixed[j]).mean(),
                    external_fpr=(groups["external"]["values"][:, j] > fixed[j]).mean(),
                    natural_fp=int((v[err] > fixed[j]).sum()), fp5=int((v > matched[j]).sum()))
        for group in ("normal", "external", *CONTROLS):
            v0 = groups[group]["values"][:, j]
            normal.append(dict(method=m, group=group, n=len(v0), median=np.median(v0),
                               cut5=matched[j], fixed_cut=fixed[j], fp5=(v0 > matched[j]).sum(),
                               fixed_fp=(v0 > fixed[j]).sum(), fixed_fpr=(v0 > fixed[j]).mean()))
        data = {}
        for source, attack, group in panels():
            w = groups[group]["values"][:, j]
            data[source, attack] = row = dict(**base, source=source, attack=attack, n=len(w),
                 auroc=auc(v, w), tpr5=(w > matched[j]).mean(), fixed_tpr=(w > fixed[j]).mean(),
                 vs_natural=auc(v[err], w), tp5=(w > matched[j]).sum(), fixed_tp=(w > fixed[j]).sum(),
                 median=np.median(w))
            reports.append(row)
        for source, panel, attacks in summary_groups():
            a = [data[source, t] for t in attacks]
            aggregate.append(dict(**base, source=source, conditions=panel, n=sum(r["n"] for r in a),
                                  **{k: np.mean([r[k] for r in a]) for k in
                                     ("auroc", "tpr5", "fixed_tpr", "vs_natural")}))
    for name, rows in (("metrics", reports), ("summary", aggregate), ("normal", normal)):
        save(dest / (name+".csv"), rows)
    return aggregate


def paired_changes(dest, lock, groups, pairs):
    """Reversals among attack/normal pairs and the number of added/lost hits."""
    clean = groups["normal"]["values"]
    cut = indices(clean, S["alpha"])
    rows = []
    for start, end in dict.fromkeys(map(tuple, pairs)):
        a, b = [lock["methods"].index(n) for n in (start, end)]
        for src, attack, key in panels():
            x = groups[key]["values"]
            u, v = x[:, a] > cut[a], x[:, b] > cut[b]
            # Similar initial scores: both fall within 2.5 percentiles of each other
            # on the test-normal empirical CDF. Exclude saturation at the two tails.
            rank = np.searchsorted(np.sort(clean[:, a]), x[:, a]) / len(clean)
            ref = (np.searchsorted(np.sort(clean[:, a]), clean[:, a]) + 0.5) / len(clean)
            match = ((np.abs(rank[:, None] - ref) <= 0.025) &
                     (rank[:, None] > 0.025) & (rank[:, None] < 0.975))
            i, k = np.where(match)
            row = dict(first=start, last=end, source=src, attack=attack, n=len(x),
                       added=int((~u & v).sum()), lost=int((u & ~v).sum()),
                       both=int((u & v).sum()), neither=int((~u & ~v).sum()),
                       similar_pairs=len(i), eligible=len(np.unique(i)))
            for tag, j in (("early", a), ("late", b)):
                diff = x[i, j] - clean[k, j]
                row[tag] = float(((diff > 0) + .5*(diff == 0)).mean()) if len(i) else ""
            rows.append(row)
    save(dest / "changes.csv", rows)


def paired_intervals(dest, lock, groups, spec):
    pairs = [(b, a) for a, b in spec["primary"].values()] + spec["controls"]
    bs = spec["bootstrap"]
    weights = resample(groups, bs["repeats"], bs["seed"])
    weights = {k: np.vstack([np.ones(len(v[0]), dtype=np.int16), v.astype(np.int16)])
               for k, v in weights.items()}
    result = {key: estimates(groups, weights, lock["methods"].index(key))
              for key in sorted(set(sum((list(p) for p in pairs), [])))}
    rows = []
    for s, p, _ in summary_groups():
        for a, b in dict.fromkeys(map(tuple, pairs)):
            d = result[a][s, p] - result[b][s, p]
            lo, hi = np.percentile(d[1:], [2.5, 97.5])
            rows.append(dict(source=s, conditions=p, measured=a, subtract=b, delta=d[0],
                             low=lo, high=hi, repeats=len(d)-1))
            if p == "eight":
                print(a, "-", b, np.round(np.array([d[0], lo, hi])*100, 3))
    save(dest / "intervals.csv", rows)


def report(dest=OUT, spec=P):
    lock, groups = load_scores(dest)
    all_rows = tabulate(dest, lock, groups)
    paired_changes(dest, lock, groups, list(spec["primary"].values()) + [[b, a] for a, b in spec["controls"]])
    for k, pair in spec["primary"].items():
        for row in all_rows:
            if row["conditions"] == "eight" and row["method"] in pair:
                print(k, row["method"], np.round([row[q]*100 for q in
                    ("auroc","tpr5","fixed_fpr","fixed_tpr","external_fpr")], 2))
    paired_intervals(dest, lock, groups, spec)


if __name__ == "__main__":
    report()
