"""Attribute unseen-vehicle alarms after scoring. No scene identifier is passed to a detector."""
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import R, data, mean, require, table
from report053 import CHECK, load, calibration, limits, alarms, C


def strata(n,e):
    # Use the original metadata, verifying the order instead of inferring vehicle class from filename.
    rows=data.external_records()
    idx=np.array([i for i,row in enumerate(rows) if row["fold"]==C["fold"]])
    np.testing.assert_array_equal(e["ids"],idx)
    for field,key in (("idx","label"),("scene","scene"),("serial","serial")):
        np.testing.assert_array_equal([rows[i][field] for i in idx],e[key])
    names=np.asarray(data.manifest()["class_names"])
    source=np.array([rows[i]["group"] for i in idx])
    pair=set(zip(n["scene"],n["label"]))
    mask=np.array([(s,c) in pair for s,c in zip(e["scene"],e["label"])])
    for c in np.unique(e["label"]):
        lab=names[c]
        take=e["label"]==c
        known=n["label"]==c
        require(set(n["scene"][known])==set(e["scene"][take&mask]),lab)
        yield lab,"seen",n,known
        yield lab,"same_scene",e,take&mask
        if np.any(take&~mask):
            yield lab,"other_scene",e,take&~mask
        for src in np.unique(source[take]):
            yield lab,src,e,take&(source==src)


def rows(n,e,cal):
    for lab,group,a,use in strata(n,e):
        scene=a["scene"][use]
        _,index=np.unique(scene,return_inverse=True)
        correct=(a["pred"]==a["label"])[use]
        serial=(a["serial"][use] if "serial" in a else
                [data.records()["normal"][i]["target_serial"] for i in a["ids"][use]])
        for k in CHECK:
            flag=alarms(a,k,limits(cal,k))[0][use]
            yield dict(label=lab,group=group,method=k,n=len(flag),scenes=len(set(scene)),
                       serials=" ".join(sorted(set(serial))),fp=flag.sum(),rate=mean(flag),
                       equal_scene=mean(np.bincount(index,flag)/np.bincount(index)),
                       correct=correct.sum(),correct_fp=flag[correct].sum(),wrong=(~correct).sum(),
                       wrong_fp=flag[~correct].sum(),median_margin=np.median(-a["gap"][use]))


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        n,e=load("normal"),load("external")
        out=table("complete/vehicle_groups",list(rows(n,e,calibration())))
        focus=out[out.method.isin(["relative","kernel_all_share","b_raw_pred"])]
        for lab in np.unique(e["label"]):
            name=data.manifest()["class_names"][lab]
            for m in CHECK:
                a=out[(out.label==name)&(out.method==m)]
                x=a[a.group.isin(["same_scene","other_scene"])]
                y=a[~a.group.isin(["same_scene","other_scene","seen"])]
                np.testing.assert_array_equal(x[["fp","n"]].sum(),y[["fp","n"]].sum())
        print(focus.round(4).to_string(index=False))
