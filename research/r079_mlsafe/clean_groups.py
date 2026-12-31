"""Offline checks of class mix and prior classifier exposure at the unchanged thresholds."""
import numpy as np

from common79 import OUT, P, ROOT, binding, d, table


def main():
    meta = d.records()
    splits = np.array([row["model_split"] for row in meta["dev"]])
    assert set(splits) == {"train", "val"}
    external = d.external_records()
    prior = d.read_pack(ROOT / P["reference"], binding())
    extension = d.read_pack(OUT / "reference.npz", dict(source=d.digest(ROOT / P["reference"]), **binding()))
    labels = np.array(d.manifest()["class_names"])
    test = d.labels("normal")[prior["normal_ids"]]
    unseen = np.array([external[i]["idx"] for i in extension["external_ids"]])
    groups = {"dev": splits, "normal": labels[test], "external": labels[unseen]}
    assert set(groups["external"]) == {"T72", "BMP2"}
    results = []
    for folder in ("paper", "normal", "layers", "r076"):
        if folder == "r076":
            data = dict(extension)
            cols = [list(prior["names"]).index(key) for key in data["names"]]
            for k in ("normal", "threshold"):
                data[k] = prior[k][..., cols]
            for k in ("dev", "normal", "external"):
                assert np.array_equal(data[k] > data["threshold"], data[k] > data["calibration_cut_replay"])
        else:
            path = OUT / folder / "scores.npz"
            data = d.read_pack(path, dict(**binding(), config=P))
            np.testing.assert_array_equal(data["normal_ids"], prior["normal_ids"])
            np.testing.assert_array_equal(data["external_ids"], extension["external_ids"])
            replay = d.read_pack(OUT / folder / "replay.npz", {"source": d.digest(path)})
            data["dev"] = replay["dev"]
        methods = np.array([k.split("_79")[0] for k in data["names"]])
        for name in dict.fromkeys(methods):
            cols = methods == name
            for group, kinds in groups.items():
                flagged = data[group][:, cols] > data["threshold"][cols]
                for kind in np.unique(kinds):
                    chosen = kinds == kind
                    results.append(dict(protocol=folder, method=name, split=group, subgroup=kind,
                                        images=int(chosen.sum()), seeds=int(cols.sum()),
                                        mean_fp=flagged[chosen].sum(0).mean(), fpr=flagged[chosen].mean()))
    table(OUT / "clean_groups.csv", results)
    print("verified fixed-threshold subgroups", len(results))


if __name__ == "__main__":
    main()
