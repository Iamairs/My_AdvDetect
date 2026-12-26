"""Within-image contrast against the cheapest rival. A diagnostic on unconditioned gaps."""
import argparse

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
import yaml

from common053 import (HERE, OUT, K, P, TAGS, mean, keep, thresholds, require, data,
                       table, identity)
import conditional053 as cc
import observe053 as obs
import occupancy053 as occ
from pilot053 import screen

V=yaml.safe_load((HERE/"rivals.yaml").read_text("utf-8"))
ROOT=OUT/"rivals"
QFILES=(*cc.FILES,"rivals.yaml","rivals053.py")
KEYS=[V["primary"],*V["energy"],*V["references"]]
require(V["rank_fraction"]==K["quiet_fraction"] and V["require_permutation"],"reference")


def tags(split):
    return ["normal"] if split==V["reference"] else [*P["ordinary"],*TAGS]+(
        ["brightness"] if split==V["source"] else [])


def path(split,tag,source):
    return ROOT/source/split/(tag+".npz")


def meta(split,tag,source):
    orig=cc.stamp(split,tag,source=="head",source=="shuffle")
    orig.update(identity(*QFILES))
    return dict(orig,procedure=source)


def pack(split,tag,source):
    return data.read_pack(path(split,tag,source),meta(split,tag,source))


def relative(cost,pred):
    i=np.arange(len(cost))
    own=cost[i,pred]
    competitors=cost.copy()
    competitors[i,pred]=np.inf
    best=competitors.min(1)
    require((best>0).all() and np.all(np.isfinite(own)),"zero cost")
    return own/best


def raw_basis(train,label,shuffled):
    if shuffled:
        label=np.random.default_rng(cc.Z["permutation_seed"]).permutation(label)
    result=[]
    for j in range(cc.CLASSES):
        x=train[label==j].reshape(-1,train.shape[-1]).astype(float)
        k=int(x.shape[1]*V["rank_fraction"])
        values,vec=eigh(x.T@x/len(x),driver="evd")
        require(values[k-1]>cc.EPS*values[-1],"rank too low for predefined tail")
        result.append(vec[:,:k].copy())
    return result


def raw_score(x,pred,bases):
    s=np.empty(len(pred))
    for j in np.unique(pred):
        use=pred==j
        z=x[use].astype(float)
        low=cc.apply(z,bases[j])
        s[use]=np.einsum("nid,nid->n",low,low)/np.einsum("nid,nid->n",z,z)
    return s


def score(d,source,model):
    pred=d["z"].argmax(1)
    if source in ("quiet","shuffle"):
        return dict(raw_tail=raw_score(d["j"],pred,model))
    head=source=="head"
    w,models=model
    h=cc.apply(cc.prepare(d,head),w)
    costs=np.stack([cc.score_class(h,m)["predicted"] for m in models],axis=1)
    return dict(cost=costs,rival_ratio=relative(costs,pred))


def run(split,source):
    panels=[(s,t) for s in (V["reference"],split) for t in tags(s)]
    needed=[]
    for s,t in panels:
        p=path(s,t,source)
        if p.exists() and p.with_suffix(".json").exists():
            pack(s,t,source)
        else:
            needed.append((s,t))
    if not needed:
        return
    head=source=="head"
    train=obs.load("fit")
    truth=train["label"]
    if source in ("quiet","shuffle"):
        model=raw_basis(train["j"],truth,source=="shuffle")
        del train
    else:
        x=cc.prepare(occ.load("fit") if head else train,head)
        del train
        w,_=cc.pooled(x)
        h=cc.apply(x,w)
        del x
        model=(w,[cc.train_class(h[truth==c]) for c in range(cc.CLASSES)])
        del h
    print("fitted",source,flush=True)
    for stage,t in needed:
        d=cc.raw(stage,t,head)
        pred=d["z"].argmax(1)
        old=data.read_pack(cc.path(stage,t,"head_" if head else ""),cc.stamp(stage,t,head,False))
        ref=cc.read(stage,t)
        np.testing.assert_array_equal(ref["pred"],pred)
        b=V["batch"]
        parts=[]
        for i in range(0,len(pred),b):
            parts.append(score({k:x[i:i+b] for k,x in d.items() if k in ("z","j","h")},source,model))
        a={k:np.concatenate([row[k] for row in parts]) for k in parts[0]}
        if "cost" in a:
            np.testing.assert_allclose(a["cost"][np.arange(len(pred)),pred],old["predicted"],rtol=1.e-7)
        data.store_pack(path(stage,t,source),dict(a,ids=ref["ids"]),meta(stage,t,source))
        print(source,stage,t,flush=True)


def joined(split):
    items=cc.combined(split)
    for t,a in items.items():
        s,g=(t,"normal") if t=="calibration" else (split,t)
        for src,key,prefix in (("responsive","rival_ratio",""),("head","head_rival","head_"),
                               ("quiet","raw_tail",""),("shuffle","raw_shuffled","")):
            b=pack(s,g,src)
            np.testing.assert_array_equal(a["ids"],b["ids"])
            if "cost" in b:
                a[prefix+"cost"]=b["cost"]
                a[key]=b["rival_ratio"]
            else:
                a[key]=b["raw_tail"]
        a["tail_energy"]=a["conditional_tail"]*a["pooled_energy"]
        a["tail_shuffled"]=a["permuted_tail"]*a["pooled_energy"]
    return items


def decision(items):
    for t,a in items.items():
        ok=keep(t,a)
        correct=a["pred"]==a["label"]
        pref=a["preference"]>thresholds(items["calibration"],"preference")[0]
        for name,select in (("all",ok),("right",ok&correct),("wrong",ok&~correct),
                            ("preference_alarm",ok&pref),("missed",ok&~pref)):
            if not select.any():
                continue
            for kind,key in (("cost","rival_ratio"),("head_cost","head_rival")):
                p=a[kind].argmin(1)
                shared=(p==a["pred"])&select
                source=(p==a["label"])&select
                detected=(a[key]>thresholds(items["calibration"],key)[0])&select
                yield dict(tag=t,rule=kind,subset=name,n=select.sum(),decision_match=shared.sum(),
                           source_match=source.sum(),other=(select&~shared&~source).sum(),
                           hits=detected.sum(),source_and_hit=(detected&source).sum(),
                           ratio=np.median(a[key][select]))


def report(split):
    items=joined(split)
    d=table("rivals/"+split+"_decision",list(decision(items)))
    print(d[(d.subset=="all")&(d.rule=="cost")].round(4).to_string(index=False),flush=True)
    frame,gate=screen(items,KEYS,"rivals/"+split)
    refs={"rival_ratio":["head_rival","preference","kernel_all_share"],
          "raw_tail":["kernel_all_share","raw_shuffled"],
          "tail_energy":["pooled_energy","tail_shuffled","kernel_all_share"]}
    passed=[k for k,r in refs.items() if gate[k] and frame.loc[k,"avg"]>=frame.loc[r,"avg"].max()+V["min_delta"]]
    print("Screen + appropriate controls:",passed,flush=True)
    return passed


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["screen","held"])
    args=parser.parse_args()
    with threadpool_limits(V["threads"]):
        if args.split==V["repeat"]:
            require(report(V["source"]),"previous screen")
        for src in ("responsive","head","quiet","shuffle"):
            run(args.split,src)
        report(args.split)
