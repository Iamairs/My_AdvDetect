"""Explain fixed scores. Neither test labels nor attack scores affect weights or thresholds."""
from common84 import (OUT, HERE, TIMES, old, np, save, digest, read, write, check, normal_sets)
from report84 import collect
from score84 import SCORES



def source_split(cuts):
    sets, _, _ = normal_sets()
    d = old.reader()
    r = d.records()
    groups = []
    config = read(old.ROOT / "outputs/mstar_linear_comparison/train_resnet18_linear/run_config.json")
    val = set(config["config"]["training"]["validation_paths"])
    records = [x for tag in sets for x in r[tag]]
    reserved = {x["output"].split("/", 1)[1] for x in records if x["model_split"] == "val"}
    check(val <= reserved and len(val) == config["validation_count"], "validation subset")
    check(sum(x["model_split"] == "train" for x in records) == config["train_count"], "training set")
    check(config["dataset_manifest_sha256"] == read(OUT / "fit.json")["data"], "dataset")
    with np.load(OUT / "source.npz", allow_pickle=False) as a:
        for tag in ("fit", "dev", "cal17"):
            np.testing.assert_array_equal([x["parent_scene"] for x in r[tag]], sets[tag]["scene"])
            np.testing.assert_array_equal(d.labels(tag), sets[tag]["label"])
            held = np.array([x["model_split"] == "val" for x in r[tag]])
            used = np.array([x["output"].split("/", 1)[1] in val for x in r[tag]])
            print(tag, "classifier train/val", len(held)-held.sum(), held.sum())
            if tag == "fit":
                continue
            np.testing.assert_array_equal(a[tag+"_scene"], sets[tag]["scene"])
            for split, mask in [("all", np.ones_like(held)), ("classifier_train", ~held),
                                ("not_training", held), ("classifier_validation", used),
                                ("not_training_or_validation", held & ~used)]:
                if not mask.any():
                    continue
                x = a[tag + "_values"][mask]
                for j, m in enumerate(SCORES):
                    groups.append(dict(group=tag, split=split, method=m, n=len(x), median=np.median(x[:, j]),
                                       fp=sum(x[:, j] > cuts[j]), fpr=np.mean(x[:, j] > cuts[j])))
                    if m == "flow":
                        print(groups[-1])
    save("source_split.csv", groups)


def analysis(packs, limits):
    series, properties, pairs, identity = [], [], [], []
    def col(d, k):
        return d["values"][:, SCORES.index(k)]
    for key, d in packs.items():
        x = d["values"]
        for j, t in enumerate(TIMES):
            rec = dict(group=key, time=t, n=len(x))
            for k in ("mse", "cos", "mag", "ang", "static", "linear"):
                rec[k] = np.median(d[k][:, j])
            series.append(rec)
        v = col(d, "flow")
        angular_fraction = col(d, "angular_part") / v
        variation_fraction = col(d, "spread") / v
        properties.append(dict(group=key, n=len(x), energy=np.median(col(d, "displacement")),
                               cosine=np.median(col(d, "cosine")), mse=np.median(v),
                               median_angular_fraction=np.median(angular_fraction),
                               median_variation_fraction=np.median(variation_fraction),
                               corr_regression=np.corrcoef(v, col(d, "regression"))[0, 1],
                               corr_endpoints=np.corrcoef(v, col(d, "endpoint_avg"))[0, 1],
                               median_rms=np.median(np.sqrt(col(d, "displacement")))))
        for other in ("endpoint_avg", "regression", "cosine", "mean_error", "md_signed"):
            a, b = v > limits[0], col(d, other) > limits[SCORES.index(other)]
            pairs.append(dict(group=key, compare=other, n=len(x), both=sum(a & b),
                              only_flow=sum(a & ~b), only_other=sum(~a & b), neither=sum(~a & ~b)))
    for src in old.P["sources"]:
        for method in ("flow", "cosine", "regression", "endpoint_avg", "md_signed"):
            j = SCORES.index(method)
            steps = []
            for tag in old.P["transfer_conditions"]:
                a, b = packs[tag], packs[src+"__"+tag]
                ids, i, k = np.intersect1d(a["ids"], b["ids"], return_indices=True)
                for field in ("label", "scene"):
                    np.testing.assert_array_equal(a[field][i], b[field][k])
                dx, tx = a["values"][i, j], b["values"][k, j]
                steps.append(dict(source=src, attack=tag, method=method, n=len(ids),
                                  direct=np.mean(dx > limits[j]), transfer=np.mean(tx > limits[j]),
                                  fraction_higher_direct=np.mean(dx > tx)))
            identity += steps + [dict(source=src, attack="six", method=method, n=sum(s["n"] for s in steps),
                                      **{f:np.mean([r[f] for r in steps]) for f in
                                         ("direct", "transfer", "fraction_higher_direct")})]
            if method in ("flow", "cosine"):
                print(identity[-1])
    save("paths.csv", series)
    save("components.csv", properties)
    save("comparison.csv", pairs)
    save("matched.csv", identity)


def main():
    packs, cuts, limits = collect()
    source_split(cuts)
    analysis(packs, limits)
    files = ("source_split.csv", "paths.csv", "components.csv", "comparison.csv", "matched.csv")
    write(OUT / "diagnostics.json", dict(source=digest(OUT/"evaluation.json"), code=digest(HERE/"diagnose84.py"),
          files={k:digest(OUT / k) for k in files}))


if __name__ == "__main__":
    main()
