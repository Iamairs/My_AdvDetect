"""Can clean activation counts account for a chip's class evidence? Uses one forward pass."""
import argparse
import time
import numpy as np
from scipy.linalg import solve
import torch
from threadpoolctl import threadpool_limits
import yaml

from common053 import (HERE,OUT,M,R,P,TAGS,DEV,Dataset,data,source,read,inputs,keep,require,
                       setup,fingerprint,identity,Pace,classifier,table,mean)
from late053 import load as late_read
from pilot053 import screen

A=yaml.safe_load((HERE/"occupancy.yaml").read_text("utf-8"))
TARGET=OUT/"occupancy"
FILES=("occupancy.yaml","occupancy053.py")
BASE=TARGET/"model.npz"
NEW=[A["primary"],*A["alternatives"]]


def packfile(split,tag):
    return TARGET/split/(tag+".npz")


def binding(split,tag):
    return dict(identity(*FILES),split=split,tag=tag)


def load(split,tag="normal"):
    return data.read_pack(packfile(split,tag),binding(split,tag))


@torch.no_grad()
def forward(net,x,pace,device=DEV):
    b=net.backbone
    pooled=[]
    counts=[]
    outputs=[]
    for i in range(0,len(x),A["batch"]):
        pace()
        inputs=torch.as_tensor(x[i:i+A["batch"]],device=device)
        final=[]
        h=b.layer4.register_forward_hook(lambda layer,inp,out:final.append(out.detach()))
        try:
            z=net(inputs)
        finally:
            h.remove()
        y=final[0].flatten(2)
        require(y.shape[1:]==(A["channels"],A["locations"]),"spatial size")
        pooled.append(y.mean(2).cpu().numpy())
        counts.append((y>0).sum(2).cpu().numpy().astype(np.uint8))
        outputs.append(z.cpu().numpy())
    return dict(h=np.concatenate(pooled),k=np.concatenate(counts),z=np.concatenate(outputs))


def capture(split,tag,x,net,pace):
    path=packfile(split,tag)
    meta=dict(binding(split,tag),images=fingerprint(x))
    if path.is_file() and path.with_suffix(".json").is_file():
        return data.read_pack(path,meta)
    tic=time.perf_counter()
    d=forward(net,x,pace)
    if split!="fit":
        prev=read(split,tag)
        np.testing.assert_array_equal(d["z"].argmax(1),prev["pred"])
    if split in ("dev","calibration","screen"):
        np.testing.assert_array_equal(d["k"],late_read(split,tag)["b_gate"]*A["locations"])
    np.testing.assert_array_equal(d["k"]==0,d["h"]==0)
    data.store_pack(path,d,dict(meta,n=len(x),peak_C=pace.maximum,seconds=time.perf_counter()-tic))
    print(split,tag,len(x),pace.maximum,flush=True)
    return d


def fit_counts(h,k,locations,prior):
    # Predict the observed sum of positive entries from count and channel, using clean samples.
    n,c=h.shape
    require(h.shape==k.shape and np.min(k)>=0 and np.max(k)<=locations,"count support")
    mean_value=h.sum(0)*locations/np.maximum(k.sum(0),1)
    sums=np.zeros((locations+1,c))
    counts=np.zeros_like(sums)
    idx=(k,np.arange(c)[None,:])
    np.add.at(sums,idx,h*locations)
    np.add.at(counts,idx,k)
    expected=(sums+prior*mean_value)/(counts+prior)
    return expected*np.arange(locations+1)[:,None]/locations


def fit(d,w,b):
    h,k,z=d["h"].astype(float),d["k"],d["z"].astype(float)
    np.testing.assert_allclose(h@w.T+b,z,atol=5e-5,rtol=1e-5)
    lookup=fit_counts(h,k,A["locations"],A["prior_positions"])
    gate=k.astype(float)/A["locations"]
    mu,s=gate.mean(0),gate.std(0,ddof=1)
    s[s<1e-12]=1
    v=(gate-mu)/s
    gram=v.T@v/(len(v)-1)
    coef=solve(gram+np.eye(len(mu))*A["ridge"],v.T@(z-z.mean(0))/(len(v)-1),assume_a="pos")
    return dict(lookup=lookup,mu=mu,sd=s,coef=coef,zmean=z.mean(0),w=w,b=b)


def center(a):
    return a-a.mean(1,keepdims=True)


def norm(a):
    return np.sqrt(np.einsum("ni,ni->n",a,a))


def unit(a):
    return a/np.maximum(norm(a)[:,None],M["floor"])


def score(d,params):
    h,k,z=d["h"].astype(float),d["k"],d["z"].astype(float)
    expected=params["lookup"][k,np.arange(k.shape[1])[None,:]]
    predicted=expected@params["w"].T+params["b"]
    simple=(k/A["locations"]-params["mu"])/params["sd"]@params["coef"]+params["zmean"]
    p,s,q=center(predicted),center(simple),center(z)
    diff=q-p
    y,r=np.argsort(-z,axis=1,kind="stable")[:,:2].T
    i=np.arange(len(y))
    return dict(logit_diff=norm(diff),logit_angle=norm(unit(q)-unit(p)),
                pair_change=np.abs(diff[i,y]-diff[i,r]),channel_diff=norm(h-expected),
                channel_fraction=norm(h-expected)/np.maximum(norm(h),M["floor"]),
                gate_ridge_error=norm(q-s),gate_ridge_angle=norm(unit(q)-unit(s)),
                estimated=predicted.argmax(1),ridge=simple.argmax(1),observed=y)


def report(split,params):
    panels={} if split=="dev" else inputs(split)
    if split=="dev":
        d=read("dev")
        panels["normal"]=d
    checks=[]
    for tag,a in panels.items():
        orig=load("calibration") if tag=="calibration" else load(split,tag)
        sc=score(orig,params)
        a.update(sc)
        use=keep(tag,a)
        checks.append(dict(tag=tag,n=use.sum(),agree=mean(sc["estimated"][use]==a["pred"][use]),
                           normal_correct=mean(a["pred"][use]==a["label"][use]),
                           estimate_correct=mean(sc["estimated"][use]==a["label"][use]),
                           ridge_correct=mean(sc["ridge"][use]==a["label"][use]),
                           score_median=np.median(sc["logit_diff"][use])))
    aux=table("occupancy/"+split+"_decision",checks)
    print(aux.round(4).to_string(index=False),flush=True)
    if split!="dev":
        screen(panels,NEW+A["controls"],"occupancy/"+split)


def run(splits):
    setup()
    net,pace=classifier(),Pace()
    tr=source(A["fit"])[0]
    d=capture("fit","normal",tr,net,pace)
    md=dict(identity(*FILES),training=data.digest(packfile("fit","normal")))
    if BASE.is_file() and BASE.with_suffix(".json").is_file():
        params=data.read_pack(BASE,md)
    else:
        params=fit(d,net.backbone.fc.weight.cpu().double().numpy(),net.backbone.fc.bias.cpu().double().numpy())
        data.store_pack(BASE,params,md)
    for split in splits:
        dataset=Dataset(split) if split!="dev" else None
        names=P["ordinary"]+list(TAGS)+(["brightness"] if split=="screen" else [])
        for tag in names if split in ("screen","held") else ["normal"]:
            x=source(split)[0] if split=="dev" else dataset.get(tag)[0]
            capture(split,tag,x,net,pace)
        if split!="calibration":
            report(split,params)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("splits",nargs="+",choices=["dev","calibration","screen","held"])
    with threadpool_limits(R["cpu_threads"]):
        run(parser.parse_args().splits)
