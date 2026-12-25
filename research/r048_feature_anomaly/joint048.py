"""Class-conditional quadratic distance for a probability-weighted tensor embedding."""
import numpy as np
from scipy.special import softmax
from scipy.linalg import cholesky,solve_triangular
from threadpoolctl import threadpool_limits
from base048 import config, OUT, data, TAGS, hashes, require
from geometry048 import gaussian, centered
from path048 import load
from pilot import pilot

Q=config("joint.yaml")
SOURCE=hashes("joint048.py","joint.yaml","geometry048.py","path048.py","path.yaml")


def coefficients(logits,mode):
    p=softmax(logits.astype(float),axis=1)
    if mode=="soft":
        return p
    if mode=="hard":
        return np.eye(p.shape[1])[p.argmax(1)]
    if mode=="ordered":
        return -np.sort(-p,axis=1)
    if mode=="top":
        return p.max(1,keepdims=True)
    if mode=="ordinary":
        return np.ones((len(p),1))
    raise KeyError(mode)


def center_ops(y):
    labels=np.unique(y)
    membership=(y[:,None]==labels).astype(float)
    return membership,membership.T/membership.sum(0)[:,None]


def fit_kernel(h,p,y,ridge):
    # The kernel is exactly the inner product of vec(p h^T), without storing 5120 channels.
    k=(h@h.T)*(p@p.T)
    u,a=center_ops(y)
    ak=a@k
    muk=ak@a.T
    kc=k-ak[y]-ak[y].T+muk[y][:,y]
    kc.flat[::len(kc)+1]+=(len(y)-len(a))*ridge
    return dict(h=h,p=p,y=y,ak=ak,a=a,muk=muk,chol=cholesky(kc,lower=True),ridge=np.array(ridge))


def score_kernel(h,p,classes,model):
    vals=[]
    y=model["y"]
    for i in range(0,len(h),Q["batch"]):
        j=slice(i,i+Q["batch"])
        c=classes[j]
        k=(h[j]@model["h"].T)*(p[j]@model["p"].T)
        mean=k@model["a"].T
        diag=(h[j]**2).sum(1)*(p[j]**2).sum(1)
        residual=diag-2*mean[np.arange(len(c)),c]+model["muk"][c,c]
        cross=k-model["ak"][c]-(mean-model["muk"][c])[:,y]
        solved=solve_triangular(model["chol"],cross.T,lower=True)
        vals.append((residual-(solved**2).sum(0))/model["ridge"])
    d=np.concatenate(vals)
    require(d.min()>-1e-6,"negative squared distance")
    return d


def screen():
    fit=load("fit")
    items={tag:load(tag) for tag in ["normal",*TAGS]}
    join={k:np.concatenate([obs[k] for obs in items.values()]) for k in ["pred","logits",*Q["features"]]}
    scores={}
    y=fit["label"]
    for feature in Q["features"]:
        model=gaussian(fit[feature],y)
        z=centered(fit[feature],model)
        x=centered(join[feature],model)
        for m in Q["modes"]:
            a=fit_kernel(z,coefficients(fit["logits"],m),y,Q["ridge"])
            scores[feature+"_"+m]=score_kernel(x,coefficients(join["logits"],m),join["pred"],a)
            del a
        print(feature,flush=True)
    z=np.ones((len(y),1))
    a=fit_kernel(z,coefficients(fit["logits"],"soft"),y,Q["ridge"])
    scores["prob_only"]=score_kernel(np.ones((len(join["pred"]),1)),coefficients(join["logits"],"soft"),join["pred"],a)
    i=0
    output={}
    for tag,a in items.items():
        n=len(a["pred"])
        output[tag]={**{k:v for k,v in a.items() if v.ndim==1},**{k:v[i:i+n] for k,v in scores.items()}}
        data.store_pack(OUT/"joint_pilot"/(tag+".npz"),output[tag],dict(source=SOURCE))
        i+=n
    pilot(lambda tag:output[tag],list(scores),name="pilot_joint")


if __name__=="__main__":
    with threadpool_limits(3):
        screen()
