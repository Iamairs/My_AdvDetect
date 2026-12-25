"""Ablations for ordinary margin and distributional extremes, no hidden representation needed."""
from threadpoolctl import threadpool_limits
import numpy as np
from base048 import config,data,OUT,TAGS,hashes
from geometry048 import gaussian,centered,distances
from path048 import load
from pilot import pilot

Q=config("control.yaml")


def index(z,c):
    y=np.arange(z.shape[1])[None,:]
    return y[y!=0].reshape(1,-1) if len(c)==0 else np.broadcast_to(y,z.shape)[y!=c[:,None]].reshape(len(c),-1)


def margins(z,c):
    return z[np.arange(len(c)),c,None]-np.take_along_axis(z,index(z,c),axis=1)


def features(z,c,kind):
    m=margins(z,c)
    if kind=="signed_root":
        return np.sign(m)*np.sqrt(abs(m))
    if kind=="signed_log":
        return np.sign(m)*np.log1p(abs(m)/Q["log_scale"])
    return m


def fit_columns(z,y):
    return {kind:gaussian(features(z,y,kind),y) for kind in Q["maps"]}


def score_columns(z,models):
    c=z.argmax(1)
    out={}
    for kind,model in models.items():
        f=features(z,c,kind)
        x=centered(f,model)
        d=x-model["means"][c]
        out[kind+"_md"]=np.sum((d@model["prec"])*d,1)
        out[kind+"_max"]=abs(d).max(1)
        out[kind+"_length"]=np.linalg.norm(d,axis=1)
    m=margins(z,c)
    gap=m.min(1)
    out.update(gap=-gap,large_gap=gap,spread=m.mean(1),runner_up_ratio=-gap/(m.mean(1)+Q["shape_floor"]),
               logit_norm=np.linalg.norm(z,axis=1))
    return out


def run():
    a=load("fit")
    models=fit_columns(a["logits"].astype(float),a["label"])
    items={}
    for tag in ("normal",*TAGS):
        a=load(tag)
        scores=score_columns(a["logits"].astype(float),models)
        items[tag]={**{k:v for k,v in a.items() if v.ndim==1},**scores}
    pilot(lambda tag:items[tag],list(scores),name="pilot_head")


if __name__=="__main__":
    with threadpool_limits(2):
        run()
