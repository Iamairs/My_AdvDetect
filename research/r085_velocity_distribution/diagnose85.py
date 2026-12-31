"""Descriptive only. Noise variation, drift in normal scale, same-image source comparisons."""
from common85 import np, TS, OUT, HERE, base, write, digest, save
from report85 import collect, SCORES


def diagnose(group, x):
    def col(name):
        return x["values"][:, SCORES.index(name)]
    def cv(key):
        return np.median(x[key].std(1)/x[key].mean(1))
    return dict(group=group,n=len(x["values"]), cv_one=cv("one"),cv_independent=cv("ind"),cv_pair=cv("anti"),
                **{f"median_{k}":np.median(col(k)) for k in SCORES},
                **{f"corr_{k}":np.corrcoef(col("transport"),col(k))[0,1]
                   for k in ("gaussian","md_displacement","zero_noise","marginal")},
                **{f"median_t{t}":np.median(x["transport"][:,j]) for j,t in enumerate(TS)})


def main():
    packs, cuts, limits = collect()
    result = []
    with np.load(OUT/"source.npz",allow_pickle=False) as src:
        for tag in ("dev","cal17"):
            result.append(diagnose(tag,{k:src[tag+"_"+k] for k in ("values","anti","one","ind","transport")}))
    result += [diagnose(k,x) for k,x in packs.items()]
    save("curves.csv",result)
    rows=[]
    for source in base.old.P["sources"]:
        for j,name in enumerate(SCORES):
            seen=[]
            for tag in base.old.P["transfer_conditions"]:
                a,b=packs[tag],packs[source+"__"+tag]
                ids,i,k=np.intersect1d(a["ids"],b["ids"],return_indices=True)
                for key in ("label","scene"):
                    np.testing.assert_array_equal(a[key][i],b[key][k])
                seen.append(dict(source=source,method=name,attack=tag,n=len(ids),
                            direct=np.mean(a["values"][i,j]>limits[j]),
                            transfer=np.mean(b["values"][k,j]>limits[j])))
            rows.extend(seen)
            rows.append(dict(source=source,method=name,attack="six",n=sum(r["n"] for r in seen),
                             **{k:np.mean([r[k] for r in seen]) for k in ("direct","transfer")}))
    save("matched.csv",rows)
    write(OUT/"diagnostics.json",dict(evaluation=digest(OUT/"evaluation.json"),code=digest(HERE/"diagnose85.py"),
          files={k:digest(OUT/k) for k in ("curves.csv","matched.csv")}))


if __name__=="__main__":
    main()
