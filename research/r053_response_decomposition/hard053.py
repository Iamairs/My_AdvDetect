"""Does the score separate two kinds of error even when their class mix is comparable?"""
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import mean,require,table,csv,data
from error_report053 import X,B,KEYS,RULE,TYPES,items


def pair_values(x,y):
    return (x[:,None]>y)+.5*(x[:,None]==y)


def draw(groups,seed,count):
    scene,idx=np.unique(groups,return_inverse=True)
    m=len(scene)
    weights=np.random.default_rng(seed).multinomial(m,np.full(m,1/m),size=count)
    return idx,weights.astype(float)


def weights_and_bounds(wins,mask,pos,neg,resampling):
    """Each bootstrap draw assigns one weight to a scene, shared by cases and controls."""
    m=resampling.shape[1]
    key=pos[:,None]*m+neg
    def counts(pair):
        by_scene=np.bincount(key.ravel(),weights=pair.ravel(),minlength=m*m).reshape(m,m)
        return np.einsum("ij,ij->i",resampling@by_scene,resampling)
    den=counts(mask)
    ok=den>0
    values=counts(wins*mask)[ok]/den[ok]
    if len(values)==0:
        return 0,np.nan,np.nan
    return len(values),*np.quantile(values,B["bounds"])


def conditioned(d,n,sel,errors):
    """Raw pair weighting within eligible label combinations; include equal-positive weights separately."""
    true=d["label"][sel,None]==n["label"][errors]
    pred=d["pred"][sel,None]==n["pred"][errors]
    different=d["scene"][sel,None]!=n["scene"][errors]
    return dict(all=np.ones_like(true),true_class=true,predicted_class=pred,
                same_confusion=true&pred,confusion_other_scene=true&pred&different)


def compare(a):
    n=a["normal"]
    for tag in [*TYPES,*["q8_"+t for t in TYPES]]:
        d=a[tag]
        c=d["paired"]
        ind,boot=draw(n["scene"][c],B["seed"],B["draws"])
        bad=n["label"][c]!=n["pred"][c]
        errors=c[bad]
        for status in ("still","common"):
            if tag.startswith("q8_") and status=="still":
                continue
            sel=d[status]
            masks=conditioned(d,n,sel,errors)
            for k in KEYS:
                wins=pair_values(d[k][sel],n[k][errors])
                for rule,pair in masks.items():
                    valid=pair.any(1)
                    freq=pair.sum(1)[valid]
                    left=(wins*pair).sum(1)[valid]
                    if k==RULE:
                        size,low,high=weights_and_bounds(wins,pair,ind[sel],ind[bad],boot)
                    else:
                        size,low,high=0,np.nan,np.nan
                    yield dict(method=k,tag=tag,subset=status,match=rule,n=sel.sum(),neg=len(errors),
                               neg_scenes=len(set(n["scene"][errors])),positives=valid.sum(),
                               negatives=pair.any(0).sum(),pairs=pair.sum(),auc=mean(wins[pair]),
                               equal_case=mean(left/freq),bootstrap=size,lo=low,hi=high)


def breakdown(a):
    n=a["normal"]
    label=np.asarray(data.manifest()["class_names"])
    for tag in TYPES:
        d=a[tag]
        ix=d["paired"]
        y=d["label"]
        wrong=n["pred"][ix]!=y
        for true in np.unique(y):
            for pred in [-1,*np.unique(n["pred"][ix][wrong&(y==true)])]:
                ok=(y==true)&wrong
                pos=(y==true)&d["still"]
                if pred>=0:
                    ok&=n["pred"][ix]==pred
                    pos&=d["pred"]==pred
                neg=ix[ok]
                yield dict(tag=tag,label=label[true],prediction=label[pred] if pred>=0 else "all",
                           negative=len(neg),neg_hit=(n[RULE][neg]>1).sum(),
                           positive=pos.sum(),pos_hit=(d[RULE][pos]>1).sum(),common=(pos&d["common"]).sum(),
                           common_hit=(pos&d["common"]&(d[RULE]>1)).sum())


def main():
    a=items()
    table("errors/by_error",list(breakdown(a)))
    d=table("errors/hard",list(compare(a)))
    expected=csv("errors/separation")
    for r in d[d.match=="all"].itertuples():
        prev=expected[(expected.method==r.method)&(expected.tag==r.tag)&
                      (expected.subset==r.subset)&(expected.outcome=="covered_wrong")]
        require(len(prev)==1,"wrong reference")
        np.testing.assert_allclose(prev.auroc.iloc[0],r.auc,atol=1.e-12)
    print(d[(d.method==RULE)&(d.tag.isin(TYPES))][["tag","subset","match","positives","negatives",
                     "pairs","auc","equal_case","lo","hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(X["threads"]):
        main()
