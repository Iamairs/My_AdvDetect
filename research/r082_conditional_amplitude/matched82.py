"""On overlapping originals, compare source models with the same score and ROC point."""
from model82 import OUT, HERE, P, S, np, digest, write, indices
from report82 import collect, save


def main():
    names, _, packs = collect()
    threshold = indices(packs["normal"]["values"], S["alpha"])
    rows = []
    for src in P["sources"]:
        for j in range(len(names)):
            sub = []
            for tag in P["transfer_conditions"]:
                a, b = packs[tag], packs[src+"__"+tag]
                ids, u, v = np.intersect1d(a["ids"], b["ids"], return_indices=True)
                for field in ("label", "scene"):
                    np.testing.assert_array_equal(a[field][u], b[field][v])
                x = a["values"][u, j] > threshold[j]
                y = b["values"][v, j] > threshold[j]
                sub.append(dict(method=names[j],source=src,attack=tag,pairs=len(ids),
                                direct_tpr=x.mean(),transfer_tpr=y.mean(),both=int(sum(x&y)),
                                only_direct=int(sum(x&~y)),only_transfer=int(sum(y&~x))))
            rows.extend(sub)
            macro = dict(method=names[j],source=src,attack="macro",
                         **{k:sum(r[k] for r in sub) for k in ("pairs","both","only_direct","only_transfer")},
                         **{k:np.mean([r[k] for r in sub]) for k in ("direct_tpr","transfer_tpr")})
            rows.append(macro)
            if names[j] in ("difference","log_difference","md_signed"):
                print(macro)
    save("same_original.csv",rows)
    write(OUT/"same_original.json", dict(code=digest(HERE/"matched82.py"),
          report=digest(OUT/"report.json"),table=digest(OUT/"same_original.csv")))


if __name__=="__main__":
    main()
