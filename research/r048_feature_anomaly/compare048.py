"""Determine whether the candidate is explained by a simpler confidence/distance rule."""
import numpy as np
from scipy.special import softmax
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from base048 import data, P, OUT, TAGS, config, hashes, require
from joint048 import fit_kernel,score_kernel,coefficients,SOURCE as JOINT
from path048 import load
from geometry048 import centered,gaussian
from pilot import pilot

Q=config("compare.yaml")


def allocate(z,kind):
    if kind in ("ordered","soft","hard","top","ordinary"):
        return coefficients(z,kind)
    p=coefficients(z,"ordered")
    if kind=="two":
        return np.column_stack((p[:,0],p[:,1:].sum(1)))
    if kind=="rank2":
        return p[:,:2]
    name,t=kind.split("_")
    return coefficients(z/Q["temperatures"][t],"ordered" if name=="sorted" else "soft")


def concatenate(h,z,mode):
    p=coefficients(z,"ordered")
    if mode=="none":
        return h
    if mode=="concat":
        return np.column_stack([h,p*np.sqrt(h.shape[1])])
    if mode=="concat_plain":
        return np.column_stack([h,p])
    if mode=="scaled":
        return p[:,:1]*h
    if mode=="scalar":
        return np.column_stack([h,p[:,:1]*np.sqrt(h.shape[1])])
    if mode=="product":
        return np.column_stack([p[:,:1]*h,(1-p[:,:1])*h])
    raise KeyError(mode)


def linear_fit(x,y):
    means=np.stack([x[y==k].mean(0) for k in np.unique(y)])
    r=x-means[y]
    cov=r.T@r/(len(y)-len(means))+Q["ridge"]*np.eye(x.shape[1])
    return means,solve(cov,np.eye(len(cov)),assume_a="pos")


def linear_score(x,c,fit):
    means,prec=fit
    r=x-means[c]
    return ((r@prec)*r).sum(1)


def fusion(md,gap,msp,refd,refgap,refp):
    def zscore(x,r):
        return (x-r.mean())/max(r.std(ddof=1),Q["floor"])
    def tail(x,r):
        return -np.log((1+len(r)-np.searchsorted(np.sort(r),x,side="left"))/(1+len(r)))
    a=zscore(np.sqrt(md),np.sqrt(refd))
    b=zscore(gap,refgap)
    u=zscore(msp,refp)
    return dict(max_z_gap=np.maximum(a,b),max_z_msp=np.maximum(a,u),
                sum_z_gap=a+b,sum_z_msp=a+u, fisher=tail(md,refd)+tail(gap,refgap),
                extreme=md*(1+msp),plain_conf=msp)


def simple(fit,h_model,obs,ref):
    h=centered(fit[Q["layer"]],h_model)
    x=centered(obs[Q["layer"]],h_model)
    y,z,c=fit["label"],obs["logits"].astype(float),obs["pred"]
    p=coefficients(z,"ordered")
    st=-np.diff(np.sort(z,axis=1)[:,-2:]).flatten()
    modes=["none","concat","concat_plain","scalar","scaled","product"]
    d={m:linear_score(concatenate(x,z,m),c,linear_fit(concatenate(h,fit["logits"],m),y)) for m in modes}
    d["gap"]=st
    d["msp"]=1-p[:,0]
    # If the fitting predictions were all one-hot, ranked covariance outside the first block is ridge I.
    power=(x*x).sum(1)/Q["ridge"]
    top=p[:,:1]*x
    collapsed=linear_score(top,c,linear_fit(h,y))
    d["onehot_limit"]=collapsed+power*(p[:,1:]**2).sum(1)
    d["onehot_top2"]=collapsed+power*(1-p[:,0])**2
    d["additive"]=d["none"]+power*(p[:,1:]**2).sum(1)
    d["fixed_amount"]=d["none"]+h.shape[1]/Q["ridge"]*(1-p[:,0])**2
    d["energy_only"]=power*(1-p[:,0])**2
    if ref is not None:
        d.update(fusion(d["none"],st,d["msp"],d["none"][ref],st[ref],d["msp"][ref]))
    return d


def run():
    fit=load("fit")
    feature=Q["layer"]
    model=gaussian(fit[feature],fit["label"])
    items={tag:load(tag) for tag in ["normal",*TAGS]}
    join={k:np.concatenate([v[k] for v in items.values()]) for k in ["pred","logits",feature]}
    ref=slice(len(items["normal"]["pred"]))
    recent=simple(fit,model,join,ref)
    h=centered(fit[feature],model)
    x=centered(join[feature],model)
    for kind in Q["variations"]:
        params=fit_kernel(h,allocate(fit["logits"],kind),fit["label"],Q["ridge"])
        recent[kind]=score_kernel(x,allocate(join["logits"],kind),join["pred"],params)
        del params
    np.testing.assert_allclose(recent["product"],recent["two"],rtol=1e-7,atol=1e-6)
    recent.pop("product")
    i=0
    stores={}
    for tag,a in items.items():
        n=len(a["pred"])
        orig=data.read_pack(OUT/"joint_pilot"/(tag+".npz"),dict(source=JOINT))
        stores[tag]={**{k:v for k,v in a.items() if v.ndim==1},**{k:v[i:i+n] for k,v in recent.items()},
                     **{k:orig[feature+"_"+k] for k in ("soft","ordered","hard")}}
        data.store_pack(OUT/"comparison"/(tag+".npz"),stores[tag],
                        dict(source=hashes("compare048.py","compare.yaml","joint048.py")))
        i+=n
    pilot(lambda t:stores[t],[*recent,"soft","ordered","hard"],name="pilot_comparison")


if __name__=="__main__":
    with threadpool_limits(3):
        run()
