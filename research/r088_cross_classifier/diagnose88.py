"""Offline attribution. None of these calculations changes any deployed score or cutoff."""
import numpy as np

from common88 import S, OUT, HERE, DATASETS, scope, cuts, save, digest, write, read
from evaluate88 import tags, load, binding
from report88 import read_groups, splits, changed, ratio, auc


def summary(ds, model, switches, compose, archived, normal_only):
    packs, methods, fixed, _ = read_groups(ds, model)
    clean = packs["normal"]
    base = clean["values"]
    roc = cuts(base)
    j = methods.index("held_md")
    index = dict(dataset=ds, target=model)
    path = OUT / ds / model
    link = binding(ds, model)
    for tag in tags(ds):
        sample = packs[tag]
        change = changed(sample)
        primary = sample["values"][:, 0]
        held = sample["values"][:, j]
        high, other = primary > roc[0], held > roc[j]
        switches.append(dict(**index, sample=tag, n=len(primary), switches=change.sum(),
                             stable=(~change).sum(), switch_frac=change.mean(),
                             median=float(np.median(primary)), median_held=float(np.median(held)),
                             switch_median=np.median(primary[change]) if change.any() else None,
                             stable_median=np.median(primary[~change]) if not change.all() else None,
                             empirical=roc[0], empirical_held=roc[j], high=high.sum(),
                             high_if_change=(high & change).sum(), high_if_stable=(high & ~change).sum(),
                             tpr_change=ratio(high, change), tpr_stable=ratio(high, ~change),
                             held_high=other.sum(), held_high_if_change=(other & change).sum(),
                             new=(high & ~other).sum(), lost=(~high & other).sum(),
                             tpr5=high.mean(), held_tpr5=other.mean(),
                             held_same_cut=(held > roc[0]).mean(),
                             fixed=(primary > fixed[0]).mean(), held_fixed=(held > fixed[j]).mean()))
        if tag in ("normal", "external"):
            continue
        raw, info = load(path, tag, link)
        mask = raw["valid"]
        gap = -raw["values"][:, methods.index("margin")]
        score = raw["values"][:, 0]
        archived.append(dict(**index, condition=tag, available=info["origin"]["available"],
                             archived=len(mask), valid=mask.sum(), mismatch=info["pred_diff"],
                             lost=(~mask).sum(), median_gap=np.median(gap[mask]),
                             excluded_median_gap=np.median(gap[~mask]) if not mask.all() else None,
                             excluded_max_gap=gap[~mask].max() if not mask.all() else None,
                             base_auc=auc(base[:, 0], primary), base_tpr5=high.mean(),
                             archive_auc=auc(base[:, 0], score), archive_tpr5=(score > roc[0]).mean(),
                             worst=high.sum()/len(mask), best=(high.sum()+(~mask).sum())/len(mask)))
    # Original accuracy and view-stability are post-hoc strata, never used in the main ROC.
    for panel, conditions in splits(ds).items():
        pos = [packs[k]["values"][:, 0] for k in conditions]
        for key, subset in (("all", np.ones(len(base), bool)),
                            ("correct", clean["label"] == clean["views"][:, 0]),
                            ("stable", ~changed(clean))):
            neg = base[subset, 0]
            t = cuts(neg)
            normal_only.append(dict(**index, panel=panel, negatives=key, n=len(neg), empirical=t,
                tpr5=np.mean([(p > t).mean() for p in pos]), auc=np.mean([auc(neg, p) for p in pos]),
                actual_full_fpr=(base[:, 0] > t).mean()))
        for method in ("within_md", "held_md", "raw", "ordinary_md"):
            k = methods.index(method)
            offset = []
            for tag in conditions:
                p = packs[tag]
                which = np.searchsorted(clean["ids"], p["ids"])
                a, b = p["values"][:, k], base[which, k]
                offset.append([np.mean(a > b), np.mean(a > roc[k]),
                               np.median(a)/roc[k], np.median(p["rms"])/np.median(clean["rms"][which])])
            win, t5, median_scaled, rms_ratio = np.mean(offset, 0)
            compose.append(dict(**index, panel=panel, method=method, paired_greater=win, tpr5=t5,
                                avg_median_over_empirical=median_scaled, avg_rms_ratio=rms_ratio))


def main():
    tables = {k: [] for k in ("switches", "paired", "archive", "strata")}
    for ds in DATASETS:
        for name in scope(ds)["targets"]:
            summary(ds, name, *tables.values())
    for k, rows in tables.items():
        save(k+".csv", rows)
    write(OUT / "diagnose.json", dict(report=digest(OUT / "report.json"), code=digest(HERE / "diagnose88.py"),
          tables={k: digest(OUT / (k+".csv")) for k in tables}))


if __name__ == "__main__":
    main()
