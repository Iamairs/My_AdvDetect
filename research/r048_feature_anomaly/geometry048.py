"""Shared covariances, head conditioning and spatial energy decomposition."""
import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from base048 import P, PROBE, require


def magnitude(x):
    return np.linalg.norm(x,axis=1)


def unit(x):
    return x/np.maximum(magnitude(x)[:,None],PROBE["floor"])


def covariance(x,labels):
    center=np.stack([x[labels==k].mean(0) for k in np.unique(labels)])
    delta=x-center[labels]
    cov=delta.T@delta/(len(x)-len(center))
    return center, cov+P["ridge"]*np.eye(x.shape[1])


def gaussian(x,labels):
    x=x.astype(float)
    mu=x.mean(0)
    sd=x.std(0,ddof=1)
    sd[sd<=PROBE["floor"]]=1
    h=(x-mu)/sd
    means,cov=covariance(h,labels)
    return dict(mu=mu,sd=sd,means=means,prec=solve(cov,np.eye(len(sd)),assume_a="pos"))


def distances(h,means,prec):
    hp=h@prec
    return (hp*h).sum(1,keepdims=True)-2*hp@means.T+((means@prec)*means).sum(1)


def centered(x,model):
    return (x-model["mu"])/model["sd"]


def md(x,model):
    return distances(centered(x,model),model["means"],model["prec"]).min(1)


def submodel(d,prefix):
    k=prefix+"__"
    return {name[len(k):]:v for name,v in d.items() if name.startswith(k)}


def flatten(d):
    return {k+"__"+name:v for k,model in d.items() for name,v in model.items()}


def fit_geometry(x,labels,weights):
    model=gaussian(x["h"],labels)
    h=centered(x["h"],model)
    _,cov=covariance(h,labels)
    dim=h.shape[1]
    # Propagate the exact same regularized covariance into logit space.
    w=weights.astype(float)*model["sd"]
    head=w.T@solve(w@cov@w.T,w,assume_a="pos")
    global_cov=h.T@h/(len(h)-1)+P["ridge"]*np.eye(dim)
    model.update(head=head,global_prec=solve(global_cov,np.eye(dim),assume_a="pos"))
    u=centered(x["spatial"].astype(float),model)
    centers=np.stack([u[labels==i].mean(0) for i in range(len(model["means"]))])
    local=(u-centers[labels]).reshape(-1,dim)
    cov_l=local.T@local/(len(local)-centers.shape[0]*centers.shape[1])+P["ridge"]*np.eye(dim)
    model.update(positions=centers,local_prec=solve(cov_l,np.eye(dim),assume_a="pos"))
    return model


def spatial_scores(u,model,cls):
    v=u-model["positions"][cls]
    n,s,d=v.shape
    flat=v.reshape(n*s,d)
    q=((flat@model["local_prec"])*flat).sum(1).reshape(n,s)
    avg=q.mean(1)
    mu=v.mean(1)
    pooled=((mu@model["local_prec"])*mu).sum(1)
    # Sum over ordered unequal pairs divided by s(s-1).
    cross=(s*pooled-avg)/(s-1)
    return dict(local_max=q.max(1),local_avg=avg,coherent_energy=pooled,
                contrast=avg-pooled,cross=cross,coherence=cross/np.maximum(avg,PROBE["floor"]))


def static_scores(x,model):
    h=centered(x["h"],model)
    full=distances(h,model["means"],model["prec"])
    head=distances(h,model["means"],model["head"])
    global_md=((h@model["global_prec"])*h).sum(1)
    conditional=full-head
    require(conditional.min()>-1e-7,"conditional covariance")
    c=full.argmin(1)
    spatial=spatial_scores(centered(x["spatial"],model),model,c)
    z=x["logits"].astype(float)
    top=np.sort(z,axis=1)[:,-2:]
    return dict(md=full.min(1),rmd=full.min(1)-global_md,global_md=global_md,
                head_md=head.min(1),head_conditional=conditional.min(1),
                spatial_ratio=full.min(1)/np.maximum(spatial["local_avg"],PROBE["floor"]),
                msp=1-softmax(z,axis=1).max(1),gap=top[:,0]-top[:,1],**spatial)
