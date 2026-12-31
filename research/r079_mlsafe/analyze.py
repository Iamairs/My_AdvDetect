"""Report same-scene paired differences at each detector's empirical ROC operating point."""
import csv

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from common79 import HERE, OUT, P, ROOT, MODEL, binding, d, table

PLAN = yaml.safe_load((HERE / "comparisons.yaml").read_text(encoding="utf-8"))


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify(folder, pack):
    original = d.read_pack(ROOT / P["reference"], binding())
    meta = d.read(OUT / folder / "scores.json")
    assert meta["info"]["heads"] == d.digest(OUT / folder / "heads.pt")
    assert meta["reference"] == d.digest(ROOT / P["reference"])
    assert len(pack["external"]) == 1013
    for tag in ["normal", *d.TAGS]:
        np.testing.assert_array_equal(pack[tag + "_ids"], original[tag + "_ids"])
        np.testing.assert_array_equal(pack[tag + "_pred"], original[tag + "_pred"])
    assert sum(len(pack[t]) for t in d.TAGS) == 5792
    np.testing.assert_array_equal(pack["threshold"], np.sort(pack["cal"], axis=0)[389])
    names = list(pack["names"])
    rows = read(OUT / folder / "attacks.csv")
    assert len(rows) == len(d.TAGS) * len(names)
    for row in rows:
        j = names.index(row["signal"])
        clean = np.sort(pack["normal"][:, j])
        adv = pack[row["attack"]][:, j]
        wins = np.searchsorted(clean, adv, "left") + np.searchsorted(clean, adv, "right")
        threshold = clean[-1 - int(P["alpha"] * len(clean))]
        assert np.isclose(wins.mean() / (2 * len(clean)), float(row["auc"]))
        assert np.isclose((adv > threshold).mean(), float(row["tpr05"]))
        assert int((adv > pack["threshold"][j]).sum()) == int(row["hits"])
    for row in read(OUT / folder / "summary.csv"):
        j = names.index(row["signal"])
        assert np.isclose((pack["normal"][:, j] > pack["threshold"][j]).mean(), float(row["fixed_fpr"]))
        assert np.isclose((pack["external"][:, j] > pack["threshold"][j]).mean(), float(row["external_fpr"]))
    print(folder, "verified rows", len(rows))


def boot_tpr(pack, col, scenes, draws):
    # Select a cut for every replicate, with a strict comparison for tied scores.
    clean = pack["normal"][:, col]
    order = np.argsort(-clean)
    weights = draws[:, scenes[pack["normal_ids"][order]]]
    cumulative = np.cumsum(weights, axis=1, dtype=np.int32)
    first = (cumulative > cumulative[:, -1:] * P["alpha"]).argmax(axis=1)
    cuts = clean[order[first]]
    tpr = []
    for tag in d.TAGS:
        adv = pack[tag][:, col]
        weights = draws[:, scenes[pack[tag + "_ids"]]]
        tpr.append(((adv > cuts[:, None]) * weights).sum(1) / weights.sum(1))
    return np.mean(tpr, axis=0)


def differences(packs, summary):
    pack = packs["paper"]
    scenes = d.subset(MODEL, "normal")["scene"]
    ids, inverse = np.unique(scenes[pack["normal_ids"]], return_inverse=True)
    lookup = np.full(len(scenes), -1, dtype=int)
    lookup[pack["normal_ids"]] = inverse
    assert all((lookup[pack[t + "_ids"]] >= 0).all() for t in d.TAGS)
    params = PLAN["bootstrap"]
    rng = np.random.default_rng(params["seed"])
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=params["draws"])
    draws = np.vstack([np.ones(len(ids), dtype=int), weights]).astype(np.int16)
    expected = {(row["protocol"], row["method"]): row["tpr05"] for row in summary}
    results = {}

    def get(key):
        if key in results:
            return results[key]
        if key == "best_single":
            # Rechoose the strongest single layer for every draw, after averaging seeds.
            options = ["layers.relu", "layers.layer1", "layers.layer2", "paper.single", "layers.layer4"]
            values = np.max([get(k) for k in options], axis=0)
        else:
            folder, method = key.split(".")
            source = packs[folder]
            names = list(source["names"])
            signals = [method] if method in names else [f"{method}_{s}" for s in P["seeds"]]
            values = np.mean([boot_tpr(source, names.index(s), lookup, draws) for s in signals], axis=0)
            assert np.isclose(values[0], expected[folder, method])
        results[key] = values
        return values

    records = []
    for folder, pairs in PLAN["pairs"].items():
        for left, right in pairs:
            prefix = "" if folder == "cross" else folder + "."
            diff = (get(prefix + left) - get(prefix + right)) * 100
            low, high = np.quantile(diff[1:], [0.025, 0.975])
            print(folder, left, right, np.round([diff[0], low, high], 2))
            records.append(dict(protocol=folder, left=left, right=right, delta_pp=diff[0],
                                low_pp=low, high_pp=high, scenes=len(ids), draws=len(diff)-1))
    return records


def aggregate(group, pack):
    summary = read(OUT / group / "summary.csv")
    attacks = read(OUT / group / "attacks.csv")
    methods = list(dict.fromkeys(row["signal"].split("_79")[0] for row in summary))
    overall, detail = [], []
    for method in methods:
        matched = [r for r in summary if r["signal"].split("_79")[0] == method]
        head = dict(protocol=group, method=method, seeds=len(matched))
        indices = [list(pack["names"]).index(r["signal"]) for r in matched]
        normal = pack["normal"][:, indices]
        flagged = normal > pack["threshold"][indices]
        summary_row = {col: np.mean([float(r[col]) for r in matched])
                       for col in ("auc", "tpr05", "fixed_fpr", "fixed_tpr",
                                   "external_fpr", "wrong_fp", "wrong_n")}
        overall.append(dict(**head, **summary_row, correct_fpr=flagged[~pack["wrong"]].mean(),
                            wrong_fpr=flagged[pack["wrong"]].mean(),
                            min_tpr05=min(float(r["tpr05"]) for r in matched),
                            max_tpr05=max(float(r["tpr05"]) for r in matched)))
        for tag in d.TAGS:
            subset = [r for r in attacks if r["signal"].split("_79")[0] == method and r["attack"] == tag]
            assert len(subset) == len(matched)
            detail.append(dict(**head, attack=tag, n=int(subset[0]["n"]),
                               **{k: np.mean([float(r[k]) for r in subset])
                                  for k in ("auc", "tpr05", "fixed_tpr")}))
    return overall, detail


def reference_results(pack):
    source = ROOT / P["reference"]
    replay = d.read_pack(OUT / "reference.npz", dict(source=d.digest(source), **binding()))
    wrong = pack["normal_pred"] != d.labels("normal")[pack["normal_ids"]]
    old = {r["signal"]: r for r in read(source.with_name("summary.csv"))}
    summary, details = [], []
    for i, method in enumerate(replay["names"]):
        j = list(pack["names"]).index(method)
        head = dict(protocol="r076", method=method, seeds=1)
        normal = pack["normal"][:, j]
        cut = pack["threshold"][j]
        assert replay["threshold"][i] == cut
        false = normal > cut
        assert np.array_equal(false, replay["normal"][:, i] > cut)
        roc_cut = np.sort(normal)[-1-int(len(normal)*P["alpha"])]
        start = len(details)
        for tag in d.TAGS:
            pos = pack[tag][:, j]
            auc = roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(pos))], np.r_[normal, pos])
            details.append(dict(**head, attack=tag, n=len(pos), auc=auc,
                                tpr05=(pos > roc_cut).mean(), fixed_tpr=(pos > cut).mean()))
        mean = {k: np.mean([row[k] for row in details[start:]]) for k in ("auc", "tpr05", "fixed_tpr")}
        row = dict(**head, **mean, fixed_fpr=false.mean(), external_fpr=(replay["external"][:, i] > cut).mean(),
                   wrong_fp=false[wrong].sum(), wrong_n=wrong.sum(), correct_fpr=false[~wrong].mean(),
                   wrong_fpr=false[wrong].mean(), min_tpr05=mean["tpr05"], max_tpr05=mean["tpr05"],
                   dev_fpr=(replay["dev"][:, i] > cut).mean())
        for key, prior in (("auc", "auc"), ("tpr05", "tpr_at_05"), ("fixed_fpr", "fpr"), ("fixed_tpr", "fixed_tpr")):
            assert np.isclose(row[key], float(old[method][prior]))
        summary.append(row)
    return summary, details


def main():
    packs, summary, attacks = {}, [], []
    for folder in ("paper", "normal", "layers"):
        pack = d.read_pack(OUT / folder / "scores.npz", dict(**binding(), config=P))
        verify(folder, pack)
        overall, detail = aggregate(folder, pack)
        summary.extend(overall)
        attacks.extend(detail)
        packs[folder] = pack
    original = ROOT / P["reference"]
    packs["r076"] = d.read_pack(original, binding())
    dev = {}
    for r in read(OUT / "same_elevation.csv"):
        key = r["protocol"], r["signal"].split("_79")[0]
        dev.setdefault(key, []).append(float(r["fpr"]))
    for r in summary:
        rates = dev[r["protocol"], r["method"]]
        assert len(rates) == r["seeds"]
        r["dev_fpr"] = np.mean(rates)
    prior, detail = reference_results(packs["r076"])
    summary.extend(prior)
    attacks.extend(detail)
    paired = differences(packs, summary)
    table(OUT / "paired.csv", paired)
    table(OUT / "summary.csv", summary)
    table(OUT / "attacks.csv", attacks)


if __name__ == "__main__":
    main()
