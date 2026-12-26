"""Test the local approximation by forward passes with real finite parameter displacements."""
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scipy.stats import spearmanr

from common052 import (K,D,F,R,OUT,DEV,Dataset,data,source,setup,require,classifier,table,
                       fingerprint,signatures,TAGS)
from fit052 import BASIS,load_fit,block
from response052 import Probe,Pace,capture
from score052 import read

KINDS = ("kernel","gain")


def directions(params):
    d = params["basis"].shape[0]
    low = params["basis"][:,:int(d*K["quiet_fraction"])]
    rng = np.random.default_rng(F["seed"])
    unit = rng.standard_normal((F["draws"],low.shape[1]))@low.T
    unit /= np.linalg.norm(unit,axis=1,keepdims=True)/np.sqrt(d)
    perm = unit[:,params["perm"]]
    start = 0
    for width in K["channels"]:
        sl = slice(start,start+width)
        np.testing.assert_allclose((unit[:,sl]**2).sum(1),(perm[:,sl]**2).sum(1),rtol=1e-10)
        start+=width
    return np.stack([unit,perm],axis=0).astype("f")


@torch.no_grad()
def direct(probe,x,kind,unit,amplitude,pace,verify):
    # Two signs and exactly the same row order and batch size for all forward calls.
    dev = torch.as_tensor(x,device=DEV)
    n = len(x)
    xx = dev.repeat(2,1,1,1)
    pace()
    base = probe.net(xx)[:n]
    result = []
    err = 0.
    for i, v in enumerate(torch.as_tensor(unit.reshape(-1,D),device=DEV)):
        u = v.new_zeros((2,D))
        u[KINDS.index(kind)] = v*amplitude
        signed = torch.stack([u,-u],axis=0).repeat_interleave(n,0)
        pace()
        z = probe.virtual(xx,signed)[0]
        if verify and i in (0,F["draws"]):
            pace()
            full = probe.explicit(xx,u)
            err = max(err,float((z[:n]-full[:n]).abs().max()))
        result.append((z.reshape(2,n,-1)-base[None]).cpu().numpy())
    val = np.stack(result).reshape(*unit.shape[:2],2,n,K["classes"])
    return val,err


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(float)))))


def summarize(t,kind,amp,unit,r,obs,err,ok):
    # A sample with a different original prediction is still kept in the same panel.
    n = len(obs["z"])
    z = obs["z"]
    orig = z.argmax(1)
    center = (r[:,:,0].astype(float)-r[:,:,1])/2
    pred = np.einsum("ncd,pkd->pknc",obs[kind],unit,dtype=float)*amp
    wins = np.broadcast_to(orig,(2,len(unit[0]),n))
    def first(a):
        return np.take_along_axis(a,wins[:,:,:,None],axis=-1)[...,0]-a.mean(3)
    measured = first(center)
    expected = first(pred)
    rows = []
    for i,method in enumerate(("flat","permuted")):
        actual = r[i]
        flip = (actual+z).argmax(-1)!=orig
        rank = spearmanr((measured[i]**2).sum(0),(expected[i]**2).sum(0)).statistic
        rows.append(dict(tag=t,kind=kind,amplitude=amp,subspace=method,n=n,
            historical_success=int(ok.sum()),draws=len(actual),literal_max_error=err,
            rms=rms(actual),linear_rms=rms(pred[i]),central_rms=rms(center[i]),
            centered_error=rms(center[i]-pred[i])/rms(pred[i]),
            quadratic_ratio=rms((actual[:,0]+actual[:,1])*.5)/rms(actual),
            corr=float(np.corrcoef(center[i].ravel(),pred[i].ravel())[0,1]),
            score_rank=rank, flips=int(flip.sum()),comparisons=flip.size,
            decision_rms=rms(measured[i]),decision_linear=rms(expected[i]),
            class_corr=float(np.corrcoef(measured[i].ravel(),expected[i].ravel())[0,1])))
    return rows


def validate(t,probe,params,dataset,pace):
    if t=="dev":
        x,_,_ = source("dev")
        mask = np.ones(len(x),bool)
        a = read("dev")
    else:
        x,info=dataset.get(t)
        mask = info["success"] if t in TAGS else np.ones(len(x),bool)
        a = read("screen",t)
    sel = np.random.default_rng(F["seed"]).permutation(len(x))[:F["sample"]]
    test = x[sel]
    tick = time.perf_counter()
    obs = capture(probe,test,pace)
    arrays = {"index":sel,"z":obs["z"],"success":mask[sel] & (t in TAGS)}
    rows = []
    for kind in KINDS:
        unit = directions(block(params,kind))
        for amp in [F["amplitude"],F["small"]] if t=="dev" else [F["amplitude"]]:
            arr,err=direct(probe,test,kind,unit,amp,pace,verify=(t=="dev"))
            stats=summarize(t,kind,amp,unit,arr,obs,err,arrays["success"])
            rows+=stats
            arrays[kind+"_"+str(amp)] = arr
            ratio=stats[0]["rms"]/stats[1]["rms"]
            print(t,kind,amp,"rms ratio",round(ratio,4),"corr",round(stats[0]["corr"],4),
                  "rank",round(stats[0]["score_rank"],4),"flips",stats[0]["flips"],
                  "max diff",err, "temp",pace.maximum, flush=True)
    meta = dict(source=signatures("finite052.py","response052.py","fit052.py"),
                basis=data.digest(BASIS),images=fingerprint(test), peak_C=pace.maximum,
                seconds=time.perf_counter()-tick, changed=int((obs["z"].argmax(1)!=a["pred"][sel]).sum()))
    data.store_pack(OUT/"finite"/(t+".npz"),arrays,meta)
    table("finite/"+t,rows)
    if t=="dev":
        a,b=rows[:2]
        checks = dict(rms_ratio=a["rms"]/b["rms"], rank=a["score_rank"],corr=a["corr"])
        passed = (checks["rms_ratio"]<=F["stability_rms"] and checks["corr"]>=F["agreement"])
        data.write(OUT/"finite/dev_gate.json",dict(passed=bool(passed),**checks))
        print("finite check",checks,passed,flush=True)


def main(tags):
    setup()
    dataset = Dataset("screen") if set(tags)!={"dev"} else None
    model=Probe(classifier())
    params=load_fit()
    pace=Pace()
    for t in tags:
        validate(t,model,params,dataset,pace)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tags",nargs="*")
    args=parser.parse_args()
    require(set(args.tags)<=set(F["groups"]), "tag")
    with threadpool_limits(R["cpu_threads"]):
        main(args.tags or F["groups"])
