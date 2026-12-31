"""Post-hoc normal-only diagnostic. Retain the original calibration line for all folds."""
from common84 import (OUT, HERE, prev, old, archive, check, read, write, save, digest, np, S,
                      normal_sets, early)
from calibrate84 import frozen
from report84 import collect
from score84 import score, SCORES
from scipy.stats import spearmanr


def main():
    nets, par, _ = frozen()
    packs, cuts, test_line = collect()
    d = old.reader()
    meta = d.records()
    sets, head, _ = normal_sets()
    inv = archive.inventory()
    base = prev.archived("normal", inv, head, evaluation=True)
    base["early"] = early("normal", inv, base["ids"])
    model_names = d.manifest()["class_names"]
    check(model_names[0] == "2S1", "class order")
    table = []

    def add(tag, values, labels, prediction):
        wrong = labels != prediction
        speed = np.sqrt(values[:, SCORES.index("displacement")])
        masks = [(name, labels==i) for i, name in enumerate(model_names)] + [
            ("other_9", labels!=0), ("all", np.ones(len(labels), bool))]
        for label, take in masks:
            for m in ("flow", "cosine", "regression", "regression_cosine"):
                j = SCORES.index(m)
                x = values[take, j]
                fp = x > cuts[j]
                tail = x > test_line[j]
                table.append(dict(group=tag, vehicle=label, method=m, n=len(x), wrong=int(wrong[take].sum()),
                                  median=np.median(x), median_speed=np.median(speed[take]),
                                  speed_correlation=spearmanr(speed[take],x).statistic,
                                  fixed_fp=int(fp.sum()), fp_correct=int(sum(fp & ~wrong[take])),
                                  fixed_fpr=fp.mean(), above_fold2=int(tail.sum()),
                                  correct_above_fold2=int(sum(tail & ~wrong[take]))))
                if label in ("2S1", "other_9") and m == "cosine":
                    print(tag, label, len(x), "median", round(np.median(x), 6),
                          "speed", round(np.median(speed[take]), 4), "fp", int(fp.sum()),
                          "corr", round(table[-1]["speed_correlation"],3), "tail", int(tail.sum()))

    with np.load(OUT/"source.npz", allow_pickle=False) as src:
        for k in ("dev", "cal17"):
            np.testing.assert_array_equal(src[k+"_scene"], [r["parent_scene"] for r in meta[k]])
            add(k, src[k+"_values"], sets[k]["label"], sets[k]["pred"])
    for fold in sorted(set(base["fold"])):
        subset = {k: v[base["fold"] == fold] for k, v in base.items()}
        check(not set(subset["scene"]) & set(par["source_scenes"]), fold)
        x = score(nets, par, subset)["values"]
        if fold == S["fold"]:
            np.testing.assert_array_equal(subset["ids"], packs["normal"]["ids"])
            np.testing.assert_allclose(x, packs["normal"]["values"], atol=1.e-11)
        add(f"fold{fold}", x, subset["label"], subset["pred"])
    save("vehicle.csv", table)
    write(OUT / "vehicle.json", dict(code=digest(HERE/"vehicle84.py"), scores=digest(OUT/"vehicle.csv"),
          source=digest(OUT/"evaluation.json"), cal=cuts[:2].tolist(), comparative=test_line[:2].tolist()))


if __name__ == "__main__":
    main()
