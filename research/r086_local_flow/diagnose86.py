"""What stays detectable when none of the eight versions changes the prediction?"""
from local86 import base, np, P, OUT, HERE, SCORES, save, digest, write, check, read
from report86 import collect
from report82 import panels, summary_groups


def main():
    packs,cuts,limits=collect()
    subsets,pairs,overlap,values=[],[],[],[]
    with np.load(OUT/"cal17.npz",allow_pickle=False) as f:
        cal=dict(f)
    for key,d in [("cal17",cal),*packs.items()]:
        views,truth=d["views"],d["label"]
        same=(views[:,1:]==views[:,:1]).all(1)
        no_correct=(views[:,1:]!=truth[:,None]).all(1)
        mask={"all":np.ones(len(same),bool),"all_same":same,"none_correct":no_correct,
              "any_change":~same,"all_correct":(views[:,1:]==truth[:,None]).all(1)}
        if key in ("normal","external"):
            mask.update(natural=(truth!=views[:,0]),clean_correct=(truth==views[:,0]))
        val=d["values"]
        keep=("local_transport","local_deep","local_displacement","local_fixed","local_hidden",
              "local_flow84","local_linear","transport","md_signed")
        y=val[:,SCORES.index(P["primary"])]>limits[SCORES.index(P["primary"])]
        for name in keep:
            j=SCORES.index(name)
            have=val[:,j]>limits[j]
            fixed=val[:,j]>cuts[j]
            for part,ix in mask.items():
                if not ix.any():
                    continue
                subsets.append(dict(group=key,subset=part,method=name,n=int(ix.sum()),
                              hits=int(have[ix].sum()),rate=have[ix].mean(),fixed_hits=int(fixed[ix].sum()),
                              fixed_rate=fixed[ix].mean(),median=np.median(val[ix,j])))
            if name!=P["primary"]:
                overlap.append(dict(group=key,other=name,n=len(y),both=sum(y&have),only_flow=sum(y&~have),
                                    only_other=sum(~y&have),neither=sum(~y&~have)))
        properties=dict(group=key,n=len(y),same=int(sum(same)),none_correct=int(sum(no_correct)),
                        image_rms=np.median(d["image_rms"]),curve_x=np.median(d["path_energy"][:,0]),
                        curve_views=np.median(d["path_energy"][:,1:].mean(1)))
        for h in ("transport","deep","displacement"):
            properties["dist_"+h]=np.median(d["dist_"+h])
            properties["spread_"+h]=np.median(d["spread_"+h])
            properties["score_"+h]=np.median(val[:,SCORES.index("local_"+h)])
        for m in ("local_deep","local_displacement","local_fixed","local_linear","transport"):
            properties["corr_"+m]=np.corrcoef(val[:,0],val[:,SCORES.index(m)])[0,1]
        values.append(properties)
    for src in base.old.P["sources"]:
        for name in ("local_transport","local_deep","local_displacement","local_flow84","transport"):
            j=SCORES.index(name)
            rows=[]
            for tag in base.old.P["transfer_conditions"]:
                a,b=packs[tag],packs[src+"__"+tag]
                ids,ia,ib=np.intersect1d(a["ids"],b["ids"],return_indices=True)
                for f in ("scene","label"):
                    np.testing.assert_array_equal(a[f][ia],b[f][ib])
                rows.append(dict(source=src,attack=tag,method=name,n=len(ids),
                            direct=np.mean(a["values"][ia,j]>limits[j]),
                            transfer=np.mean(b["values"][ib,j]>limits[j])))
            pairs+=rows+[dict(source=src,attack="six",method=name,n=sum(r["n"] for r in rows),
                        **{k:np.mean([r[k] for r in rows]) for k in ("direct","transfer")})]
    files={"subsets.csv":subsets,"matched.csv":pairs,"overlap.csv":overlap,"variation.csv":values}
    for path,records in files.items():
        save(path,records)
    write(OUT/"diagnostics.json",dict(code=digest(HERE/"diagnose86.py"),ref=digest(OUT/"evaluation.json"),
          files={k:digest(OUT/k) for k in files}))


if __name__=="__main__":
    main()
