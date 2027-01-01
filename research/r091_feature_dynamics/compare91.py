"""Post-hoc diagnostics. Never optimize a detector with these tables."""
import csv
import yaml

from inputs91 import (np, ROOT, HERE, OUT, FIELDS, load_scores, read, write, save, panels,
                      summary_groups, digest, check)
from report91 import paired_intervals

Q = yaml.safe_load((HERE/"analysis.yaml").read_text(encoding="utf-8"))
REF = yaml.safe_load((HERE.parent/"r090_trajectory_comparison"/"protocol.yaml").read_text(encoding="utf-8"))
DIRECT = REF["attacks"]
TARGET = OUT/"comparison"


def records(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def columns(pair, tag, keys):
    lock, packs = pair
    return packs[tag]["values"][:, [lock["methods"].index(k) for k in keys]]


def equal_sides(adv, normal, window):
    """Pair close ranks and ensure exact marginal balance for all matching variables.

    Within each attacked item, use only opposite occupied orthants. Each eligible
    orthant receives equal mass shared across its candidate controls. In dimension
    one this is exactly 20 below and 20 above. Exclude boundary strata altogether.
    """
    n, axes = normal.shape
    order = np.argsort(normal, axis=0)
    ranks = np.argsort(order, axis=0)
    ix = np.column_stack([np.searchsorted(normal[order[:, k], k], adv[:, k]) for k in range(axes)])
    selected = np.flatnonzero(((ix >= window) & (ix <= n-window)).all(1))
    index = order[ix[selected, 0, None] + np.arange(-window, window), 0]
    gap = ranks[index] - ix[selected, None, :]
    keep = ((gap >= -window) & (gap < window)).all(2)
    region = (gap < 0) @ (1 << np.arange(axes))
    counts = np.empty((len(selected), 2**axes), dtype=int)
    for j in range(2**axes):
        counts[:, j] = ((region == j) & keep).sum(1)
    val = np.take_along_axis(np.where(counts[:, ::-1] > 0, counts, 0), region, axis=1)
    mass = keep * (val > 0) / np.maximum(1, val)
    use = mass.sum(1) > 0
    mass = mass[use] / mass[use].sum(1, keepdims=True)
    return selected[use], index[use], mass


def matching(runs):
    spec = Q["match"]
    anchor = spec["anchors"]
    keys = anchor + [f"pc_shift_{i:02}" for i in range(2, 17)] + ["pc_16"]
    frozen = [f"fixed_shift_{i:02}" for i in range(1, 17)]
    names = keys + frozen

    def matrix(tag):
        return np.column_stack([columns(runs["r091"], tag, keys),
                                columns(runs["linearized"], tag, frozen)])

    neg = matrix("normal")
    rows = []
    for dim, same_items in [(1, False), (2, False), (1, True), (3, False)]:
        by_source, by_group = {}, {}
        for source, attack, tag in panels():
            pos = matrix(tag)
            i, j, w = equal_sides(pos[:, :dim], neg[:, :dim], spec["each_side"])
            if same_items:
                subset = equal_sides(pos[:, :2], neg[:, :2], spec["each_side"])[0]
                pick = np.isin(i, subset)
                i, j, w = i[pick], j[pick], w[pick]
                np.testing.assert_array_equal(i, subset)
            # Every eligible attacked input has unit mass, regardless of number of controls.
            g = pos[i, None, :] - neg[j]
            wins = (((g > 0) + 0.5*(g == 0))*w[:, :, None]).sum(1)
            np.testing.assert_allclose(wins[:, :dim], 0.5, atol=1.e-12)
            row = runs["r091"][1][tag]
            by_group[source, attack] = (len(pos), wins, (w > 0).sum(), row["ids"][i], row["scene"][i])
            by_source[source, attack] = [attack]
        for src, group, tags in [(*k, v) for k, v in by_source.items()] + list(summary_groups()):
            a = [by_group[src, k] for k in tags]
            total, seen = sum(v[0] for v in a), np.concatenate([v[1] for v in a])
            unique, scenes = [len(np.unique(np.concatenate([v[k] for v in a]))) for k in (3, 4)]
            agg = seen.mean(0) if len(seen) else [None] * len(names)
            rows.append(dict(source=src, conditions=group, balanced=dim, restrict_to_two=int(same_items), total=total, matched=len(seen),
                             images=unique, scenes=scenes, pairs=sum(v[2] for v in a), **dict(zip(names, agg))))
            if group == "eight":
                print("Matched", dim, len(seen), unique, scenes, sum(v[2] for v in a),
                      {k: round(rows[-1][k]*100, 2) for k in anchor + spec["outcome"] if rows[-1][k] is not None})
    save(TARGET/"matched.csv", rows)
    original = records(OUT/"diagnostic"/"matched.csv")
    base = {(r["source"], r["conditions"]): r for r in rows if r["balanced"] == 1 and not r["restrict_to_two"]}
    for row in original:
        r = base[row["source"], row["attack"]]
        check((r["matched"], r["pairs"]) == (int(row["selected"]), int(row["pairs"])), "match count")
        if row["above"]:
            np.testing.assert_allclose(r[row["method"]], float(row["above"]), atol=1.e-13)


def more_intervals(runs):
    for run in ("r091", "r092", "r093"):
        dest = TARGET/run
        dest.mkdir(exist_ok=True)
        p = Q["other_pairs"]
        spec = Q["comparison"] if run == "r093" else dict(primary={}, controls=p[run], bootstrap=p["bootstrap"])
        paired_intervals(dest, *runs[run], spec)


def check_old(main):
    result = {}
    for run, pairs in Q["prior"].items():
        dest = ROOT / REF["runs"][run]
        log, lock = read(dest/"evaluation.json"), read(dest/"lock.json")
        check(log.get("lock", log.get("fit_lock")) == digest(dest/"lock.json"), "previous lock")
        col = [lock["methods"].index(x) for x in pairs]
        error = np.zeros(len(pairs))
        unit = 1.
        if run == "r087":
            # The r087 score is expressed in units of the mean MSE on the dev split.
            with np.load(dest/"source.npz", allow_pickle=False) as src:
                unit = src["unit_full_feature"][-1]
                np.testing.assert_allclose(unit, src["dev_full_feature"][:, -1].mean())
        for tag, row in main[1].items():
            file = dest/"scores"/(tag+".npz")
            check(log["groups"][tag]["sha"] == digest(file), tag)
            with np.load(file, allow_pickle=False) as src:
                for f in FIELDS:
                    np.testing.assert_array_equal(src[f], row[f])
                if run == "r087":
                    np.testing.assert_allclose(src["values"][:, col]*unit, src["full_feature"][:, -1:])
                diff = np.abs(src["values"][:, col]*unit - columns(main, tag, list(pairs.values())))
                error = np.maximum(error, diff.max(0))
        result[run] = dict(zip(pairs, error.tolist()))
        print(run, result[run])
        check(error.max() < 1e-8, "previous scores")
    return result


def review(run, data, base):
    """Use the rank sum identity to independently reproduce tabulated ROC areas."""
    from scipy.stats import rankdata
    folder = ROOT/Q["runs"][run]
    lock, packs = data
    normal, ext = packs["normal"], packs["external"]
    names = lock["methods"]
    x = normal["values"]
    neg = len(x)
    err = normal["label"] != normal["pred"]
    check(neg == REF["normal"] and len(ext["label"]) == REF["unseen"] and
          err.sum() == REF["natural_errors"], "normal cohorts")
    check(len(packs) == 26 and set(packs) == set(base[1]), "sample identity")
    if run != "linearized":
        file = folder/("cal17.npz" if run == "r093" else "source.npz")
        with np.load(file, allow_pickle=False) as z:
            cal = z["values" if run == "r093" else "cal17"]
        check(len(cal) == REF["calibration"], "calibration")
        np.testing.assert_array_equal(np.sort(cal, axis=0)[REF["rank"]-1], lock["cuts"])
    cutoff = np.asarray(lock["cuts"])
    roc = np.sort(x, axis=0)[-(int(neg*REF["max_fpr"])+1)]
    tab = {(r["source"], r["attack"], r["method"]): r for r in records(folder/"metrics.csv")}
    max_gap, relative, differences = 0., 0., 0
    for tag, pack in packs.items():
        for f in FIELDS:
            np.testing.assert_array_equal(pack[f], base[1][tag][f])
        if run == "r093":
            np.testing.assert_array_equal(pack["pred"], pack["original_pred"])
            np.testing.assert_array_equal(columns(data, tag, ["rate_01"]), columns(data, tag, ["static_01"]))
        if run in ("r094", "r095"):
            np.testing.assert_array_equal(pack["pred"], pack["choices"][:, -1 if run == "r094" else 0])
        if run == "linearized":
            np.testing.assert_allclose(columns(data, tag, ["fixed_shift_01"]),
                                       columns(base, tag, ["pc_shift_01"]), atol=1.e-14)
        check(np.isfinite(pack["values"]).all(), tag)
        md0 = columns(base, tag, ["md_signed"])
        md1 = columns(data, tag, ["md_signed"])
        gap = float(np.abs(md1-md0).max())
        max_gap = max(gap, max_gap)
        relative = max(relative, float(np.max(np.abs(md1-md0)/md0)))
        base_cut = base[0]["cuts"][base[0]["methods"].index("md_signed")]
        differences += int(((md0 > base_cut) != (md1 > cutoff[names.index("md_signed")])).sum())
        if run not in ("r093", "r094", "r095"):
            np.testing.assert_allclose(md0, md1, atol=1.e-9)
    result = {}
    for src, tag, group in panels():
        pack, y = packs[group], packs[group]["values"]
        n = len(y)
        check(n == REF["sources"][src][DIRECT.index(tag)], "attack count")
        check((pack["pred"] != pack["label"]).all(), "unsuccessful example")
        ix = np.searchsorted(normal["ids"], pack["ids"])
        for field in ("ids", "scene", "label"):
            np.testing.assert_array_equal(normal[field][ix], pack[field])
        np.testing.assert_array_equal(normal["pred"][ix], pack["label"])
        rank = rankdata(np.concatenate([x, y]), method="average", axis=0)
        auc = (rank[neg:].sum(0) - n*(n+1)/2)/(neg*n)
        hit, fixed = (y > roc).sum(0), (y > cutoff).sum(0)
        result[src, tag] = np.stack([auc, hit/n, fixed/n], axis=1)
        rows = [tab[src, tag, key] for key in names]
        for k, vec in [("auroc", auc), ("tp5", hit), ("fixed_tp", fixed),
                       ("fixed_fpr", (x > cutoff).mean(0)), ("fp5", (x > roc).sum(0)),
                       ("external_fpr", (ext["values"] > cutoff).mean(0)),
                       ("natural_fp", (x[err] > cutoff).sum(0))]:
            np.testing.assert_allclose(vec, [float(v[k]) for v in rows], atol=1.e-12, rtol=1.e-12)
    summaries = {(v["source"], v["conditions"], v["method"]): v for v in records(folder/"summary.csv")}
    for src, group, tags in summary_groups():
        agg = np.mean([result[src, tag] for tag in tags], axis=0)
        vals = [[float(summaries[src, group, key][k]) for k in ("auroc", "tpr5", "fixed_tpr")] for key in names]
        np.testing.assert_allclose(agg, vals, atol=1.e-12, rtol=1.e-12)
    return dict(groups=len(packs), total=sum(len(v["ids"]) for v in packs.values()), columns=len(names),
                max_delta_MD=max_gap, max_relative_MD=relative, fixed_MD_flips=differences,
                group_metrics=len(tab), aggregate_metrics=len(summaries),
                registry=digest(folder/"evaluation.json"))


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    runs = {k: load_scores(ROOT/v) for k, v in Q["runs"].items()}
    base = runs["r091"]
    print("Reading scores and checking earlier single-pass controls")
    prior = check_old(base)
    audit = {}
    for k, data in runs.items():
        audit[k] = review(k, data, base)
        print(k, audit[k])
    matching(runs)
    more_intervals(runs)
    write(TARGET/"review.json", dict(comparisons=audit, earlier=prior,
                                    analysis=digest(HERE/"analysis.yaml"), code=digest(HERE/"compare91.py")))


if __name__ == "__main__":
    main()
