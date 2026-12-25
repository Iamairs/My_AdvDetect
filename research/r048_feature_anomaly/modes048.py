"""Gaussian likelihood ratios for variance inflation along fixed normal-image modes."""
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from base048 import OUT,P,TAGS,require,config,table,data,hashes
from path048 import load
from directions048 import SOURCE as DSOURCE
from geometry048 import gaussian,covariance,centered,flatten,submodel
from pilot import pilot

Q=config("modes.yaml")
SOURCE=hashes("modes048.py","modes.yaml","path048.py","path.yaml","geometry048.py","directions048.py")


def whitened_modes(cov,change):
    moment=change.T@change/len(change)
    eigen,v=eigh(moment,cov)
    eigen=eigen[::-1].clip(min=0)
    v=v[:,::-1]
    require(eigen.mean()>Q["floor"],"no response")
    eigen=eigen/eigen.mean()*Q["scale"]
    return v,eigen


def fit_one(chips,diffs,k):
    model=gaussian(chips[k],chips["label"])
    _,cov=covariance(centered(chips[k],model),chips["label"])
    for key in Q["responses"]:
        change=diffs[k+"_"+key].astype(float)/model["sd"]
        v,eig=whitened_modes(cov,change)
        model[key+"_axes"]=v
        model[key+"_eigen"]=eig
    return model


def fit_all():
    obs=load("fit")
    diff=data.read_pack(OUT/"derivatives.npz",dict(source=DSOURCE))
    result={k:fit_one(obs,diff,k) for k in Q["features"]}
    models=flatten(result)
    data.store_pack(OUT/"modes.npz",models,dict(source=SOURCE))
    return result


def score_modes(x,cls,model):
    r=centered(x,model)-model["means"][cls]
    md=((r@model["prec"])*r).sum(1)
    out=dict(md=md)
    for key in Q["responses"]:
        v,eig=model[key+"_axes"],model[key+"_eigen"]
        power=(r@v)**2
        require(np.allclose(power.sum(1),md,rtol=1e-7),"orthonormal")
        weights=eig/(1+eig)
        out[key+"_lr"]=power@weights
        out[key+"_local"]=power@eig
        out[key+"_high"]=power[:,:Q["rank"]].sum(1)
        out[key+"_low"]=power[:,Q["rank"]:].sum(1)
        out[key+"_reverse"]=power@weights[::-1]
        out[key+"_fraction"]=out[key+"_lr"]/np.maximum(md,Q["floor"])
    return out


def scores(obs,models):
    return {k+"_"+short:v for k,m in models.items()
            for short,v in score_modes(obs[k],obs["pred"],m).items()}


def run():
    models=fit_all()
    items={}
    for tag in ["normal",*TAGS]:
        obs=load(tag)
        results=scores(obs,models)
        items[tag]={**{k:z for k,z in obs.items() if z.ndim==1},**results}
        data.store_pack(OUT/"mode_pilot"/(tag+".npz"),items[tag],dict(source=SOURCE))
    pilot(lambda tag:items[tag],list(results),name="pilot_modes")
    table("eigen",[dict(feature=k,response=t,first32_fraction=m[t+"_eigen"][:Q["rank"]].sum()/m[t+"_eigen"].sum(),
                      first=m[t+"_eigen"][0],last=m[t+"_eigen"][-1]) for k,m in models.items() for t in Q["responses"]])


if __name__=="__main__":
    with threadpool_limits(3):
        run()
