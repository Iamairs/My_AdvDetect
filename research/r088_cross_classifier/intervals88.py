"""Paired bootstrap. Resample scenes on MSTAR, and images within each class on CIFAR."""
import numpy as np
from report88 import (S, HERE, OUT, DATASETS, scope, splits, read_groups, write,
                      save, digest, check, cuts, measure)

B = S["bootstrap"]


def weights(ds, groups):
    base = groups["normal"]
    scene = np.unique(base["scene"])
    q = len(scene)
    mass = np.ones((1+B["repeats"], q), dtype=np.int32)
    rng = np.random.default_rng(B["seed"])
    if ds == "mstar":
        mass[1:] = rng.multinomial(q, np.ones(q)/q, size=B["repeats"])
    else:
        np.testing.assert_array_equal(base["ids"], scene)
        for label in np.unique(base["label"]):
            mask = base["label"] == label
            n = int(mask.sum())
            mass[1:, mask] = rng.multinomial(n, np.ones(n)/n, size=B["repeats"])
    lookup = {}
    for tag, p in groups.items():
        if tag != "external":
            lookup[tag] = np.searchsorted(scene, p["scene"])
            np.testing.assert_array_equal(scene[lookup[tag]], p["scene"])
    return mass, lookup


def estimates(ds, packs, names, fixed):
    x = packs["normal"]["values"]
    mass, index = weights(ds, packs)
    result = {}
    for j, method in enumerate(names):
        neg = x[:, j]
        order = np.argsort(neg)
        sorted_neg = neg[order]
        out = {}
        for tag in scope(ds)["conditions"]:
            p = packs[tag]["values"][:, j]
            left = np.searchsorted(sorted_neg, p, side="left")
            right = np.searchsorted(sorted_neg, p, side="right")
            out[tag] = (p, left, right, p > fixed[j])
        segments = {key: [] for key in splits(ds)}
        for first in range(0, len(mass), B["chunk"]):
            w = mass[first:first+B["chunk"]]
            ref = w[:, index["normal"][order]]
            cumulative = np.pad(ref.cumsum(1, dtype=np.int32), ((0, 0), (1, 0)))
            total = cumulative[:, -1]
            rank = total-(total*S["alpha"]).astype(int)
            cutoff = sorted_neg[(cumulative[:, 1:] < rank[:, None]).sum(1)]
            fpr = ref[:, sorted_neg > fixed[j]].sum(1)/total
            parts = {}
            for tag, (pos, l, r, alarm) in out.items():
                wt = w[:, index[tag]]
                n = wt.sum(1)
                check((n > 0).all(), "missing resampled positives")
                auc = ((cumulative[:, l]+cumulative[:, r])*wt).sum(1)/(2.*total*n)
                t5 = (wt*(pos > cutoff[:, None])).sum(1)/n
                tpr = wt[:, alarm].sum(1)/n
                parts[tag] = np.column_stack((auc, t5, fpr, tpr))
            for panel, tags in splits(ds).items():
                segments[panel].append(np.mean([parts[k] for k in tags], axis=0))
        for panel, tags in splits(ds).items():
            z = np.vstack(segments[panel])
            direct = [measure(neg, out[k][0], fixed[j], cuts(neg)) for k in tags]
            check(len(z) == B["repeats"]+1, "number of resamples")
            for col, field in enumerate(("auc", "tpr5", "fpr", "tpr")):
                np.testing.assert_allclose(z[0, col], np.mean([m[field] for m in direct]), atol=1.e-10)
                result[panel, method, field] = z[:, col]
    return result


def main():
    rows = []
    for ds in DATASETS:
        for name in scope(ds)["targets"]:
            packs, methods, fixed, _ = read_groups(ds, name)
            results = estimates(ds, packs, methods, fixed)
            for (panel, method, field), v in results.items():
                sub = [""] + (methods[1:] if method == S["primary"] else [])
                for control in sub:
                    diff = v-results[panel, control, field] if control else v
                    low, high = np.quantile(diff[1:], [.025, .975])
                    rows.append(dict(dataset=ds, target=name, source=name, panel=panel, metric=field,
                                     method=method, subtract=control, value=diff[0], low=low, high=high))
                    if field == "tpr5" and method == S["primary"] and control in ("", "held_md", "raw"):
                        print(ds, name, panel, control or "estimate",
                              np.round(np.array([diff[0], low, high])*100, 2), flush=True)
    save("intervals.csv", rows)
    write(OUT / "intervals.json", dict(code=digest(HERE / "intervals88.py"), config=B,
          report=digest(OUT / "report.json"), table=digest(OUT / "intervals.csv")))


if __name__ == "__main__":
    main()
