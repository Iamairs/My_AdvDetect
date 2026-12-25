"""Fold 0 only. Descriptive ROC points, no deployment threshold selection."""
import numpy as np
from scipy.stats import rankdata
from base048 import (P,OUT,TAGS,table,require)
from capture048 import get

BASE=["md","msp","gap"]


def roc_auc(pos,neg):
    n=len(pos)
    return (rankdata(np.r_[pos,neg])[:n].sum()-n*(n+1)/2)/(n*len(neg))


def threshold(z,deploy=False):
    n=len(z)
    rank=int(np.ceil((n+1)*(1-P["alpha"]))) if deploy else n-int(np.floor(n*P["alpha"]))
    require(0<rank<=n and np.isfinite(z).all(),"threshold")
    return np.partition(z,rank-1)[rank-1]


def pilot(loader,keys,tags=TAGS,name="pilot"):
    clean=loader("normal")
    by_id={j:i for i,j in enumerate(clean["ids"])}
    records=[]
    for tag in tags:
        x=loader(tag)
        use=x["fold"]==P["pilot_fold"]
        ok=use & x["success"]
        ids=np.array([by_id[j] for j in x["ids"][use]])
        paired=np.array([by_id[j] for j in x["ids"][ok]])
        require((clean["fold"][ids]==P["pilot_fold"]).all(),"fold")
        for k in keys:
            neg=clean[k][ids]
            pos=x[k][ok]
            cutoff=threshold(neg)
            records.append(dict(method=k,tag=tag,n=len(neg),success=len(pos),auroc=roc_auc(pos,neg),
                                tpr5=(pos>cutoff).mean(),fpr=(neg>cutoff).mean(),
                                tpr1=(pos>np.sort(neg)[len(neg)-int(.01*len(neg))-1]).mean(),
                                paired=(pos>clean[k][paired]).mean(),
                                zshift=(np.median(pos)-np.median(neg))/np.std(neg)))
    df=table(name+"_cells",records)
    t=df.pivot(index="method",columns="tag",values="tpr5")[tags]
    t.columns=[k.replace("autoattack","aa").replace("_255","") for k in tags]
    t.insert(0,"AUC",df.groupby("method").auroc.mean())
    t.insert(1,"TPR5",df.groupby("method").tpr5.mean())
    t.insert(2,"TPR1",df.groupby("method").tpr1.mean())
    res=t.sort_values("TPR5",ascending=False)
    table(name,res.reset_index())
    print((res*100).round(2).to_string(),flush=True)


if __name__=="__main__":
    completed=[k for k in TAGS if (OUT/"scores"/(k+".json")).is_file()]
    keys=[k for ks in P["first"].values() for k in ks]
    pilot(get,keys,completed,"pilot" if completed==TAGS else "preview")
