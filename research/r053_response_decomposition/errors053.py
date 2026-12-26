"""Evaluate class disagreement on all available ordinary errors and two boundary-oriented groups."""
import time

import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from common053 import (HERE,OUT,K,setup,identity,data,require,Probe,Pace,
                       classifier,fingerprint,read)
import observe053 as obs
import occupancy053 as occ
import conditional053 as cc
import rivals053 as rv
import validation053 as val
import confirm053 as full
import geometry048 as md
from factors053 import capture

X=yaml.safe_load((HERE/"errors.yaml").read_text("utf-8"))
PATH=OUT/"errors"
SOURCES=(*val.FILES,"errors.yaml","errors053.py","factors053.py","occupancy053.py")
ROLES=X["inputs"]
CAL="calibration"
require(md.P["ridge"]==X["md_ridge"] and set(ROLES)==set(val.V["roles"]+[
    "q8_"+k for k in val.V["quantization"]]),"comparison settings")


def path(t):
    return PATH/(t+".npz")


def meta(t):
    training=data.digest(obs.path("fit","normal"))
    head=data.digest(occ.packfile("fit","normal"))
    source=occ.packfile(CAL,"normal") if t==CAL else full.path(t)
    reference=rv.path(CAL,"normal","responsive") if t==CAL else (
        val.path(t) if t in val.V["roles"] else None)
    return dict(identity(*SOURCES),tag=t,training=training,head=head,scores=data.digest(source),
                md_source=data.digest(HERE.parent/"r048_feature_anomaly"/"geometry048.py"),
                reuse=None if reference is None else data.digest(reference))


def load(t):
    return data.read_pack(path(t),meta(t))


def head_model():
    a=occ.load("fit")
    y=data.labels("fit")
    np.testing.assert_array_equal(obs.load("fit")["label"],y)
    g=md.gaussian(a["h"],y)
    h=cc.prepare(a,True)
    w,_=cc.pooled(h)
    f=cc.apply(h,w)
    return g,w,[cc.train_class(f[y==j]) for j in range(K["classes"])]


def head_scores(h,model):
    g,w,classes=model
    cost=md.distances(md.centered(h.astype(float),g),g["means"],g["prec"])
    f=cc.apply(cc.prepare({"h":h},True),w)
    lm=np.stack([cc.score_class(f,m)["predicted"] for m in classes],axis=1)
    return cost,lm


def pack(d,gradient,h,model):
    feature,head=head_scores(h,model)
    out=dict(ids=d["ids"],cost=gradient,feature=feature,linear=head)
    for field,key in zip(("cost","feature","linear"),X["conflicts"],strict=True):
        a=out[field]
        require((a>0).all() and np.isfinite(a).all(),"distance")
        out[key]=rv.relative(a,d["pred"])
        np.testing.assert_array_equal(out[key]>1.,a.argmin(1)!=d["pred"])
    return out


def calibration(model):
    d=read(CAL)
    known=rv.pack(CAL,"normal","responsive")
    old=rv.pack(CAL,"normal","head")
    h=occ.load(CAL)
    for a in (known,old):
        np.testing.assert_array_equal(a["ids"],d["ids"])
    np.testing.assert_array_equal(h["z"].argmax(1),d["pred"])
    out=pack(d,known["cost"],h["h"],model)
    np.testing.assert_allclose(out["linear"],old["cost"],rtol=1.e-7)
    np.testing.assert_array_equal(out["disagreement"]>1,known["rival_ratio"]>1)
    data.store_pack(path(CAL),out,dict(meta(CAL),n=len(out["ids"])))


def new_rows(net,pace,x,ids,ref,model):
    features=[]
    def save(net,args):
        features.append(args[0].detach().cpu().numpy())
    hook=net.net.backbone.fc.register_forward_pre_hook(save)
    try:
        z,j,_=capture(net,[x],pace)
    finally:
        hook.remove()
    np.testing.assert_array_equal(ref.argmax(1),z[0].argmax(1))
    np.testing.assert_allclose(ref,z[0],atol=X["alignment"],rtol=X["alignment"])
    raw=dict(j=j[0,0],ids=ids)
    costs=val.calculate(raw,*model)["cost"]
    return costs,np.concatenate(features)


def score_one(t,net,pace,normal,model,hm):
    tic=time.perf_counter()
    x,old=full.source(t,normal)
    d=full.load(t)
    np.testing.assert_array_equal(old["ids"],d["ids"])
    require(fingerprint(x)==data.read(full.path(t).with_suffix(".json"))["images"],"input identity")
    cost=np.empty((len(x),K["classes"]),float)
    h=np.empty((len(x),occ.A["channels"]),np.float32)
    take=np.ones(len(x),bool)
    if t in val.V["roles"]:
        saved=data.read_pack(val.path(t),val.meta(t))
        ix=full.positions(d["ids"],saved["ids"])
        np.testing.assert_array_equal(d["ids"][ix],saved["ids"])
        cost[ix]=saved["cost"]
        old_head=occ.forward(net.net,x[ix],pace)
        np.testing.assert_array_equal(old_head["z"].argmax(1),d["pred"][ix])
        h[ix]=old_head["h"]
        take[ix]=False
        np.testing.assert_array_equal(take,~d["sampled"])
    cost[take],h[take]=new_rows(net,pace,x[take],d["ids"][take],d["z"][take],model)
    out=pack(d,cost,h,hm)
    metadata=dict(meta(t),n=len(x),added=int(take.sum()),images=fingerprint(x),
                  elapsed=time.perf_counter()-tic,peak_C=pace.maximum)
    data.store_pack(path(t),out,metadata)
    print(t,"n",len(x),"new",take.sum(),"time",round(metadata["elapsed"],1),"peak",pace.maximum,flush=True)


def main():
    todo=[]
    for t in [CAL,*ROLES]:
        if path(t).exists() and path(t).with_suffix(".json").exists():
            load(t)
        else:
            todo.append(t)
    if not todo:
        print("all error checks present",flush=True)
        return
    setup()
    hm=head_model()
    if CAL in todo:
        calibration(hm)
        todo.remove(CAL)
    if not todo:
        return
    model=val.model()
    net,pace=Probe(classifier()),Pace()
    normal=data.clean("normal")
    for t in todo:
        score_one(t,net,pace,normal,model,hm)


if __name__=="__main__":
    with threadpool_limits(X["threads"]):
        main()
