"""Test whether sensitivity of the *relative* excess over a runner-up adds more than a scalar gap."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from common053 import (P,M,K,R,HERE,OUT,TAGS,load_fit,block,inputs,keep,require,table,data,
                       thresholds,mean,cut,auc,identity)
from observe053 import load as observed, path as rawpath
from pilot053 import screen as evaluate

Q=yaml.safe_load((HERE/"contrast.yaml").read_text("utf-8"))
NEW=Q["compare"]
ROOT=OUT/"contrast"
FILES=("contrast.yaml","contrast053.py")
require(Q["target_tail"]==M["fpr"][0],"target rate")


def basis():
    p=block(load_fit(),"kernel")
    v=p["basis"][:,:int(K["quiet_fraction"]*len(p["basis"]))]
    return v.astype(float),v[p["perm"]].astype(float)


def gram(j):
    return j@j.swapaxes(1,2)


def energy(a):
    # tr(C A C) with C=I-11'/K. A is a batch of response Gram matrices.
    return np.trace(a,axis1=1,axis2=2)-a.sum((1,2))/a.shape[-1]


def operator(z,tau):
    """Rows compare one winner with every rival. The winner's own row is identically zero."""
    n,c=z.shape
    win=z.argmax(1)
    row=np.arange(n)
    m=(z[row,win,None]-z)/tau
    s=1/(-np.expm1(-np.maximum(m,Q["minimum_separation"])))
    s[row,win]=0.
    op=np.eye(c)[win][:,None,:]-np.eye(c)[None]
    return op*s[:,:,None]


def weighted(a,t):
    return energy((t@a)@t.swapaxes(1,2))


def contrast(z,full,low,random):
    z=z.astype(float)
    c=z.shape[1]
    d=energy(full)
    require((d>0).all() and c==K["classes"],"nonzero response")
    original=energy(low)/d
    results={"centered":original}
    for key,temp in zip(("half","relative","twice"),Q["temperatures"],strict=True):
        w=operator(z,temp)
        results[key]=weighted(low,w)/d
        if temp!=Q["main_temperature"]:
            continue
        global_factor=weighted(full,w)/d
        scale=energy(gram(w))/(c-1)
        # Pretend selection affects every output direction by precisely the same fraction.
        results.update(directional_removed=original*global_factor,
                       isotropic=original*scale, isotropic_only=scale,unprojected=global_factor,
                       random_relative=weighted(random,w)/d)
        top=np.sort(z,axis=1)[:,-2:]
        g=np.maximum(top[:,1]-top[:,0],Q["minimum_separation"])
        results["simple"]=original/(-np.expm1(-g))**2
        results["pooled"]=original*(1.+1./((c-1)*g**2))
    require(set(results)==set(NEW) and all(np.isfinite(v).all() for v in results.values()),"contrast keys")
    return results


def response(z,j,bases):
    v,r=bases
    full,low,random=gram(j),gram(j@v),gram(j@r)
    a=contrast(z,full,low,random)
    a.update(gram=full,projected=low,shuffled=random,z=z)
    return a


def compute(z,j,bases):
    parts=[]
    for i in range(0,len(z),R["batch"]):
        sl=slice(i,i+R["batch"])
        parts.append(response(z[sl].astype(float),j[sl].astype(float),bases))
    return {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}


def path(split,t):
    return ROOT/split/(t+".npz")


def meta(split,t):
    return dict(identity(*FILES),inputs=data.digest(rawpath(split,t)),split=split,tag=t)


def load(split,t="normal"):
    return data.read_pack(path(split,t),meta(split,t))


def fill(items,split,allow_compute=True):
    bases=None
    for t,item in items.items():
        stage,tag=(split,t) if t!="calibration" else ("calibration","normal")
        f=path(stage,tag)
        if not f.is_file() or not f.with_suffix(".json").is_file():
            require(allow_compute,"absent contrast")
            if bases is None:
                bases=basis()
            d=observed(stage,tag)
            for k in ("ids","scene","label","success","fold"):
                np.testing.assert_array_equal(d[k],item[k])
            out=compute(d["z"],d["j"],bases)
            data.store_pack(f,dict(out,ids=d["ids"]),meta(stage,tag))
        a=load(stage,tag)
        np.testing.assert_array_equal(item["ids"],a["ids"])
        np.testing.assert_array_equal(item["pred"],a["z"].argmax(1))
        for key in NEW:
            item[key]=a[key]
    return items


def union(items):
    cal=items["calibration"]
    main=Q["target_tail"]
    for scheme,alpha,beta in (("fixed",main,None),("equal",main/2,main/2),
                              ("small",main-Q["small_tail"],Q["small_tail"])):
        t=cut(cal["kernel_all_share"],alpha)
        g=-Q["margin_reference"] if beta is None else cut(cal["gap"],beta)
        for tag,a in items.items():
            sel=keep(tag,a)
            s=a["kernel_all_share"][sel]>t
            r=a["gap"][sel]>g
            yield dict(scheme=scheme,tag=tag,threshold=t,max_gap=-g,n=len(r),both=(s&r).sum(),
                       only_share=(s&~r).sum(),only_gap=(r&~s).sum(),neither=(~s&~r).sum(),
                       rate=mean(r|s),share_rate=mean(s),gap_rate=mean(r))


def detail(items,keys):
    cal=items["calibration"]
    for tag,a in items.items():
        sel=keep(tag,a)
        alt=a["gap"][sel]>-Q["margin_reference"]
        old=a["kernel_all_share"][sel]>thresholds(cal,"kernel_all_share")[0]
        for key in keys:
            t,q=thresholds(cal,key)
            s=a[key][sel]
            hits=s>t
            x=items["normal"][key]
            wrong=(a["label"]!=a["pred"])[sel]
            yield dict(tag=tag,method=key,n=len(s),hits=hits.sum(),rate=hits.mean(),
                       auc=auc(s,x) if tag in TAGS else np.nan,strict=(s>q).sum(),
                       wrong=wrong.sum(),wrong_alert=(hits&wrong).sum(),extra=(hits&~old).sum(),
                       not_small=(hits&~old&~alt).sum(),lost=(old&~hits).sum(),small=alt.sum())


def passes(frame):
    old=frame.loc["kernel_all_share"]
    g=Q["compute_full_if"]
    ok=(frame.avg-old.avg>=g["average_delta"]) & (frame.six>=g["six"]) & (
        frame.two-old.two>=g["small_gain"]) & (frame.same_four-old.same_four>=g["same_four_delta"]) & (
        frame.worst<=g["max_control"])
    return ok


def report(items,split):
    keys=NEW+Q["baseline"]
    df,_=evaluate(items,keys,"contrast/"+split+"_summary")
    table("contrast/"+split+"_cells",list(detail(items,keys)))
    comb=table("contrast/"+split+"_union",list(union(items)))
    print("Union by rule",flush=True)
    for label,f in comb.groupby("scheme"):
        x=f.set_index("tag")
        print(label,round(x.loc[TAGS,"rate"].mean(),4),x.loc[P["ordinary"],"rate"].round(4).tolist())
    print("Contrast criteria",passes(df).loc[NEW].to_dict(),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("split",choices=["screen","held"])
    args=a.parse_args()
    with threadpool_limits(R["cpu_threads"]):
        report(fill(inputs(args.split),args.split),args.split)
