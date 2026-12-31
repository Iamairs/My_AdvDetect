"""Descriptive comparison on intersecting IDs only. The ROC point is unchanged."""
from common83 import S, OUT, HERE, old, np, digest, indices, write, save
from paths83 import SCORES
from report83 import collect


def main():
    _, groups = collect()
    limits = indices(groups["normal"]["values"], S["alpha"])
    results = []
    for src in old.P["sources"]:
        for method in ("gap", "initial", "md_signed"):
            j = SCORES.index(method)
            report = []
            for tag in old.P["transfer_conditions"]:
                a, b = groups[tag], groups[src + "__" + tag]
                ids, i, k = np.intersect1d(a["ids"], b["ids"], return_indices=True)
                for field in ("scene", "label"):
                    np.testing.assert_array_equal(a[field][i], b[field][k])
                direct = a["values"][i, j] > limits[j]
                transfer = b["values"][k, j] > limits[j]
                report.append(dict(source=src, method=method, attack=tag, n=len(ids),
                                   direct=direct.mean(), transfer=transfer.mean(),
                                   only_direct=int(sum(direct & ~transfer)),
                                   only_transfer=int(sum(~direct & transfer))))
            out = dict(source=src, method=method, attack="six",
                       **{f: sum(r[f] for r in report) for f in ("n", "only_direct", "only_transfer")},
                       **{f: np.mean([r[f] for r in report]) for f in ("direct", "transfer")})
            print(out)
            results += report + [out]
    save("matched.csv", results)
    write(OUT / "matched.json", dict(input=digest(OUT / "evaluation.json"), code=digest(HERE / "matched83.py"),
          table=digest(OUT / "matched.csv")))


if __name__ == "__main__":
    main()
