"""独立核算已保存特征对应的距离、拟合和阈值，不读取原有协方差或检测器公式。"""
import argparse
import math
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

from base074 import (A, S, SEEDS, OUT, TARGETS, b, read, write, check, stamp, digest, signatures)
from metrics074 import PROBES, COLUMNS, REPORT, ev, cal


def model(v, y):
    # 独立地按真实类中心化，加载分类器的原始十类得分。
    dc = v.astype(np.float64)
    mu = np.vstack([dc[y==k].mean(0) for k in range(10)])
    r = dc-mu[y]
    s = np.linalg.norm(r)/math.sqrt((len(v)-10)*v.shape[1])
    return mu,s,r/s


def factor(x):
    a = x.T@x/(len(x)-10)
    a[np.diag_indices_from(a)] += S["ridge"]
    return cholesky(a, lower=True)


def distance(L,v):
    z = solve_triangular(L,v.T,lower=True,check_finite=False)
    return np.einsum("ij,ij->j",z,z)


def basis():
    # Helmert 对比，避开原实现的 QR 基。
    mat = np.zeros((10,9))
    for i in range(1,10):
        mat[:i,i-1]=1.
        mat[i,i-1]=-i
        mat[:,i-1] /= math.sqrt(i*(i+1))
    np.testing.assert_allclose(mat.T@mat,np.eye(9),atol=1e-12)
    return mat


def build(f):
    labels=f["label"]
    state=model(f["z"]@basis(),labels)
    net=f["signed"].astype(np.float64)
    sd=net.std(0,ddof=1)
    sd[sd<1e-8]=1.
    mu=np.vstack([net[labels==k].mean(0) for k in range(10)])
    d={"state":state[:2],"state_chol":factor(state[2]),"sd":sd,"center":mu,
       "md":factor((net-mu[labels])/sd)}
    for k in PROBES:
        m,s,r=model(f["delta_"+k],labels)
        d[k]=(m,s,factor(r),factor(np.hstack([state[2],r])))
    return d


def calculate(d,g):
    pred=g["z"].argmax(1)
    np.testing.assert_array_equal(pred,g["pred"])
    m,s=d["state"]
    v=(g["z"]@basis()-m[pred])/s
    raw=distance(d["state_chol"],v)
    x=(g["signed"]-d["center"][pred])/d["sd"]
    out={"score_state":raw,"md":distance(d["md"],x)}
    for k in PROBES:
        delta=g["delta_"+k].astype(np.float64)
        mu,scale,L,U=d[k]
        res=(delta-mu[pred])/scale
        y=distance(L,res)
        joint=distance(U,np.column_stack([v,res]))
        out[k+"_response"]=(delta**2).mean(1)
        out[k+"_joint"]=joint
        out[k+"_change"]=y
        out[k+"_independent"]=raw+y
        out[k+"_residual"]=joint-raw
    check(set(out)==set(COLUMNS),"columns")
    return out


def read_np(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def compare(d,filename):
    v=read_np(filename)
    q=calculate(d,v)
    worst=0.0
    for k in q:
        eps=6e-7 if k.endswith("_response") else 3e-8
        np.testing.assert_allclose(v[k],q[k],atol=3e-12,rtol=eps,err_msg=str(filename)+" "+k)
        error=np.max(np.abs(v[k]-q[k])/np.maximum(1e-9,np.abs(q[k])))
        worst=max(float(error),worst)
    for k in PROBES:
        np.testing.assert_allclose(v[k+"_joint"],v["score_state"]+v[k+"_residual"],rtol=1e-12)
    return dict(n=len(v["ids"]),numeric_max=worst,values=len(v["ids"])*len(q))


def verify_limits(target):
    n=read_np(cal.path(target,"normal"))
    source=read_np(cal.path(target,"cal17"))
    q=read(cal.DEST /target/"thresholds.json")
    counts={}
    for key in ["source","1","2","pilot"]:
        v=source if key=="source" else n
        ids=np.asarray(q["cal_ids"][key])
        if key in ("1","2"):
            np.testing.assert_array_equal(np.flatnonzero(v["fold"]==int(key)),ids)
            test=v["fold"]==3-int(key)
            check(not set(v["scene"][test]) & set(v["scene"][ids]), "scene leakage")
        if key=="source":
            check(not set(v["scene"])&set(n["scene"]), "source leakage")
        for rule,rate in [("fixed",S["main_alpha"]),("strict",S["strict_alpha"])]:
            k=int(np.ceil((len(ids)+1)*(1-rate)))-1
            for name in COLUMNS:
                cut=float(np.partition(v[name][ids], k)[k])
                check(cut==q["limits"][key][rule][name],(key,rule,name))
        counts[key]=len(ids)
    return counts


def run(only):
    meta={}
    for target in TARGETS:
        if only and only!=target:
            continue
        print(stamp(),target,flush=True)
        model=build(read_np(cal.path(target,"fit")))
        refs={k:cal.path(target,k) for k in cal.NORMAL if cal.path(target,k).with_suffix(".json").exists()}
        if not only:
            refs.update({k:ev.path(target,k) for k in ev.groups(target)})
        detail={tag:compare(model,f) for tag,f in refs.items()}
        n=sum(q["values"] for q in detail.values())
        print(stamp(),target,n,"maximum relative",max(q["numeric_max"] for q in detail.values()),flush=True)
        if not only:
            meta[target]=dict(counts=verify_limits(target),groups=detail,values=n)
    if not only:
        write(REPORT/"numerical_audit.json",dict(at=stamp(),evaluation=ev.complete(),targets=meta,
              code=signatures("numeric074.py")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--normal",choices=TARGETS)
    with threadpool_limits(2):
        run(p.parse_args().normal)
