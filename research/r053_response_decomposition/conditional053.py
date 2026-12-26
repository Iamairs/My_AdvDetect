"""Do class-specific normal second moments improve gradient anomaly detection without gaps?"""
import argparse

import numpy as np
from scipy.linalg import eigh, helmert
from threadpoolctl import threadpool_limits
import yaml

from common053 import HERE, P, K, TAGS, OUT, data, require, inputs, table, identity, read
import observe053 as obs
import occupancy053 as occ
import contrast053 as ct
from pilot053 import screen

Z=yaml.safe_load((HERE/"conditional.yaml").read_text("utf-8"))
ROOT=OUT/"conditional"
FILES=("conditional.yaml","conditional053.py")
TARGETS=[Z["primary"],*Z["variants"]]
CLASSES=K["classes"]
EPS=Z["epsilon"]


def prepare(raw,head):
    if head:
        f=raw["h"].astype(float)[:,None,:]
    else:
        # Orthonormal contrasts exactly preserve the norm after removing common logit motion.
        f=helmert(CLASSES)@raw["j"].astype(float)
    norm=np.sqrt(np.einsum("nij,nij->n",f,f))
    require((norm>EPS).all(),"zero response")
    return f/norm[:,None,None]


def pooled(x):
    flat=x.reshape(-1,x.shape[-1])
    val,vec=eigh(flat.T@flat/len(x),driver="evd")
    require(val[0]>-val[-1]*EPS,"negative covariance")
    sel=val>val[-1]*EPS
    w=vec[:,sel]/np.sqrt(val[sel])
    return w,val


def apply(x,w):
    sh=x.shape
    return (x.reshape(-1,sh[-1])@w).reshape(*sh[:2],-1)


def train_class(h):
    d=h.shape[-1]
    h=h.reshape(len(h),-1,d)
    m=h.reshape(-1,d)
    val,vec=eigh(m.T@m/len(h),driver="evd")
    require(val[0]>-EPS*max(1,val[-1]),"negative within-class eigenvalue")
    rho=Z["shrink_global"]
    return vec,1./(rho+(1.-rho)*np.maximum(0,val))


def score_class(h,model):
    vec,weights=model
    y=apply(h,vec)
    e=np.einsum("nid,nid->nd",y,y)
    k=int(Z["tail_fraction"]*len(weights))
    total=e.sum(1)
    c=e@weights
    return dict(predicted=c,pooled_energy=total,preference=c/total,conditional_tail=e[:,:k].sum(1)/total)


def orientation(h,labels,dev,permuted):
    """Different class matrices see the very same development chips. Truth only checks fit."""
    rng=np.random.default_rng(Z["permutation_seed"])
    if permuted:
        labels=rng.permutation(labels)
    model=[]
    stats=[]
    for cls in range(CLASSES):
        mask=labels==cls
        model.append(train_class(h[mask]))
        stats.append(score_class(dev,model[-1]))
    return model,{k:np.stack([d[k] for d in stats],1) for k in stats[0]}


def summarize(scores,truth,source,shuffled):
    rows=[]
    for k,q in scores.items():
        if k=="pooled_energy":
            continue
        own=q[np.arange(len(q)),truth]
        ranks=(q<own[:,None]).sum(1)
        avg=(q.sum(1)-own)/(q.shape[1]-1)
        rows.append(dict(source=source,permuted=shuffled,metric=k,n=len(q),
                         own=np.median(own),other=np.median(avg),ratio=np.median(own/avg),
                         lower=np.mean(own<avg),best=np.mean(ranks==0),
                         lower_than_other=1.-ranks.mean()/(q.shape[1]-1)))
    return rows


def batch_score(model,h,pred):
    vals={k:np.empty(len(h)) for k in TARGETS}
    for cls in np.unique(pred):
        sel=pred==cls
        out=score_class(h[sel],model[cls])
        for k,v in out.items():
            vals[k][sel]=v
    return vals


def raw(split,t,head):
    return occ.load(split,t) if head else obs.load(split,t)


def stamp(split,t,head,permuted):
    path=occ.packfile if head else obs.path
    return dict(identity(*FILES),training=data.digest(path(Z["fit"],"normal")),
                scores=data.digest(path(split,t)),labels=data.digest(obs.path(Z["fit"],"normal")),
                split=split,tag=t,head=head,shuffled=permuted)


def path(split,t,prefix):
    return ROOT/(prefix or "gradient")/split/(t+".npz")


def produce(stages,head,permuted):
    prefix="head_" if head else ("permuted_" if permuted else "")
    tag="head" if head else "gradient"
    train=raw(Z["fit"],"normal",head)
    fit=obs.load(Z["fit"]) if head else train
    y=fit["label"]
    require(len(y)==len(train["z"]),"train sizes")
    np.testing.assert_array_equal(fit["z"].argmax(1),train["z"].argmax(1))
    del fit
    x=prepare(train,head)
    del train
    w,vals=pooled(x)
    h=apply(x,w)
    del x
    hm=h.reshape(-1,h.shape[-1])
    err=np.max(abs(hm.T@hm/len(h)-np.eye(h.shape[-1])))
    require(err<Z["max_validation_error"],"whitening")
    d=raw(Z["check"],"normal",head)
    dev=apply(prepare(d,head),w)
    labels=read("dev")["label"]
    np.testing.assert_array_equal(d["z"].argmax(1),read("dev")["pred"])
    print(tag,prefix,"rank",h.shape[-1],"min",vals.min(),"error",err,flush=True)
    model,s=orientation(h,y,dev,permuted)
    del h,hm,d,dev
    summary=table("conditional/"+prefix+"dev",summarize(s,labels,tag,permuted))
    print(summary.round(4).to_string(index=False),flush=True)
    for stage in stages:
        tags=["normal"] if stage=="calibration" else [*P["ordinary"],*TAGS]
        if stage=="screen":
            tags.append("brightness")
        for name in tags:
            loc=path(stage,name,prefix)
            md=stamp(stage,name,head,permuted)
            if loc.exists() and loc.with_suffix(".json").exists():
                data.read_pack(loc,md)
                continue
            a=raw(stage,name,head)
            ref=read(stage,name)
            pred=a["z"].argmax(1)
            np.testing.assert_array_equal(pred,ref["pred"])
            parts=[]
            b=Z["runtime"]["chunks"]
            for i in range(0,len(pred),b):
                sl=slice(i,i+b)
                x=prepare({k:arr[sl] for k,arr in a.items() if k in ("h","j")},head)
                parts.append(batch_score(model,apply(x,w),pred[sl]))
            pack={k:np.concatenate([row[k] for row in parts]) for k in TARGETS}
            require(all(np.all(np.isfinite(z)) for z in pack.values()),"conditional score")
            data.store_pack(loc,dict(pack,ids=ref["ids"]),dict(md,rank=w.shape[1],error=err))
        print("scored",stage,prefix,flush=True)


def combined(stage):
    items=ct.fill(inputs(stage),stage,False)
    for t,a in items.items():
        split,tag=(stage,t) if t!="calibration" else (t,"normal")
        for prefix,head,shuffle in [("",False,False),("head_",True,False),("permuted_",False,True)]:
            rec=data.read_pack(path(split,tag,prefix),stamp(split,tag,head,shuffle))
            np.testing.assert_array_equal(rec["ids"],a["ids"])
            if shuffle:
                np.testing.assert_allclose(rec["pooled_energy"],a["pooled_energy"],rtol=1.e-8)
                a.update(permuted=rec["predicted"],permuted_preference=rec["preference"],
                         permuted_tail=rec["conditional_tail"])
            else:
                a.update({prefix+k:rec[k] for k in TARGETS})
    return items


def report(stage):
    items=combined(stage)
    frame,passed=screen(items,TARGETS+Z["comparisons"],"conditional/"+stage)
    accepted=[]
    for name,other in (("predicted","permuted"),("preference","permuted_preference"),
                       ("conditional_tail","permuted_tail")):
        refs=[other,"pooled_energy","kernel_all_share"]
        if passed[name] and frame.loc[name,"avg"]>=frame.loc[refs,"avg"].max()+Z["avg_gain"]:
            accepted.append(name)
    print("label effect and performance",accepted,flush=True)
    return accepted


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=["fit","screen","report","held"])
    op=p.parse_args().operation
    with threadpool_limits(Z["runtime"]["threads"]):
        if op=="held":
            require(report("screen"),"screen not passed")
        if op!="report":
            stages={"fit":[],"screen":["calibration","screen"],"held":["held"]}[op]
            for head,shuffle in [(False,False),(False,True),(True,False)]:
                produce(stages,head,shuffle)
        if op!="fit":
            report("held" if op=="held" else "screen")
