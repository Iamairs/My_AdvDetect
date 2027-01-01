"""Normal-only breakdown of locked false alarms by classifier split. Do not recalibrate."""
from compare91 import ROOT, Q, TARGET, read, save, np, digest, check
from inputs91 import old


def main():
    reader = old.reader()
    records = reader.records()
    rows = []
    for run, sub in Q["runs"].items():
        if run == "linearized":
            continue
        d = ROOT/sub
        lock = read(d/"lock.json")
        check(digest(d/"lock.json") == read(d/"evaluation.json")["lock"], run)
        for stage in ("dev", "cal17"):
            original = records[stage]
            check({r["model_split"] for r in original} == {"train", "val"}, "classifier splits")
            seen = np.asarray([r["model_split"] == "train" for r in original])
            check(seen.sum() == {"dev": 358, "cal17": 352}[stage], stage)
            check(all(int(r["depression_degrees"]) == 17 for r in original), "source angle")
            if run == "r093":
                name, field = stage+".npz", "values"
            else:
                name, field = "source.npz", stage
            expected = lock["source"] if "source" in lock else lock["files"][name]
            check(digest(d/name) == expected, name)
            with np.load(d/name, allow_pickle=False) as file:
                scores = file[field]
            check(scores.shape == (len(original), len(lock["methods"])), run)
            if stage == "cal17":
                np.testing.assert_array_equal(np.sort(scores, axis=0)[389], lock["cuts"])
            for key, mask in (("all", np.ones_like(seen)), ("train", seen), ("validation", ~seen)):
                subvalues = scores[mask]
                for i, method in enumerate(lock["methods"]):
                    x, cut = subvalues[:, i], lock["cuts"][i]
                    item = dict(run=run, method=method, split=stage, classifier_split=key, n=len(x),
                                median=np.median(x), p95=np.quantile(x, .95), fixed_cut=cut,
                                fp=int((x > cut).sum()), fpr=(x > cut).mean())
                    rows.append(item)
                    if run == "r095" and method in ("md_signed", "drift_09"):
                        print(stage, method, key, item["fp"], len(x), round(item["median"], 3))
    save(TARGET/"source_splits.csv", rows)


if __name__ == "__main__":
    main()
