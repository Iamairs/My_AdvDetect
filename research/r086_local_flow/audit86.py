"""Independent sklearn checks and identity comparisons for three frozen score sets."""
from local86 import np, OUT, HERE, check, read, write, digest, SCORES
from report86 import collect
from contrasts86 import NAMES,DST
from explain86 import collect as contrasts
from replay86 import collect as compact
from pack86 import FOLDER,METHODS
from audit85 import verify,rows
from sklearn.metrics import roc_auc_score


def verify_aux(folder,name):
    for k,sha in read(folder/name)["files"].items():
        check(digest(folder/k)==sha,k)


def main():
    d,c,l=collect()
    with np.load(OUT/"cal17.npz",allow_pickle=False) as f:
        primary=verify(OUT,SCORES,d,c,l,f["values"])
    groups,cuts,lines,rounded=contrasts()
    with np.load(DST/"cal17.npz",allow_pickle=False) as f:
        controls=verify(DST,NAMES,groups,cuts,lines,f["values"])
        calibration=f["values"].copy()
        check(np.all(f["views"]==f["views"][:,:1]),"17 degree changes")
    packed,cut,lim=compact()
    with np.load(FOLDER/"cal17.npz",allow_pickle=False) as f:
        v=f["values"].copy()
    np.testing.assert_allclose(np.sort(v,axis=0)[389],cut,rtol=1.e-5)
    check(((v>cut).sum(0)==19).all(),"source alarms")
    # These use previously frozen thresholds, not a new order statistic after float rounding.
    for a,b in [("matrix","raw_gaussian"),("neural","local_raw"),("center","raw_center")]:
        j=METHODS.index(a)
        i=NAMES.index(b)
        check(cut[j]==cuts[i],"changed threshold")
        v[:,j]=calibration[:,i]
        for group,pack in packed.items():
            ref=groups[group]
            np.testing.assert_array_equal(pack["views"],ref["views"])
            for key in ("pred","label","scene","ids"):
                np.testing.assert_array_equal(pack[key],ref[key])
            for p,q in [(cut[j],cuts[i]),(lim[j],lines[i])]:
                np.testing.assert_array_equal(pack["values"][:,j]>p,ref["values"][:,i]>q)
    deployment=verify(FOLDER,METHODS,packed,cut,lim,v)
    for r in rows(DST,"grid.csv"):
        g=r["attack"]
        y=rounded[g]
        good=y["pred"]!=y["label"]
        i=NAMES.index(r["method"])
        normal=groups["normal"]["values"][:,i]
        for prefix, data in (("float",groups[g]),("quant",y)):
            x=data["values"][good,i]
            np.testing.assert_allclose(roc_auc_score(np.r_[np.zeros(len(normal)),np.ones(len(x))],
                                                      np.r_[normal,x]),float(r[prefix+"_auc"]))
            check(sum(x>lines[i])==int(r[prefix+"_tp"]),prefix)
    for name in ("normal_check.json","uncertainty.json"):
        verify_aux(FOLDER,name)
    verify_aux(OUT,"diagnostics.json")
    check(all(int(x["alarm_changed"])+int(x["prediction_changed"])==0 for x in rows(FOLDER,"single.csv")),
          "single and batched decisions")
    for row in rows(FOLDER,"scene_check.csv"):
        def rate(method):
            return next(float(r["tpr5"]) for r in rows(FOLDER,"summary.csv")
                   if all(r[k]==row[k] for k in ("source","conditions")) and r["method"]==method)
        np.testing.assert_allclose(float(row["observed"]),rate(row["method"])-
                                   (rate(row["subtract"]) if row["subtract"] else 0.),atol=1.e-12)
    with np.load(FOLDER/"normal_folds.npz",allow_pickle=False) as data:
        check(len(np.unique(data["ids"]))==2425,"fold coverage")
        for r in rows(FOLDER,"normal_folds.csv"):
            idx=np.ones(2425,bool) if r["group"]=="pooled" else data["fold"]==int(r["group"][-1])
            if r["subset"]!="all":
                continue
            j=METHODS.index(r["method"])
            assert int(r["n"])==sum(idx) and int(r["fp"])==sum(data["values"][idx,j]>cut[j])
    print(primary,controls,deployment)
    write(OUT/"audit.json",dict(primary=primary,controls=controls,compact=deployment,
        quantized=len(rows(DST,"grid.csv")),decision_differences=0,single=len(rows(FOLDER,"single.csv")),
        code=digest(HERE/"audit86.py")))


if __name__=="__main__":
    main()
