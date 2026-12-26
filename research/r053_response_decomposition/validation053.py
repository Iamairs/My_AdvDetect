"""Fixed, post hoc evaluation of which image gets a different class under the gradient model."""
import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from common053 import HERE,OUT,M,K,require,identity,data,read,table,keep,mean,cut
import observe053 as obs
import conditional053 as cc
import contrast053 as ct
import rivals053 as rv
from disagreement053 import match_count
from confirm053 import load,positions

V=yaml.safe_load((HERE/"validation.yaml").read_text("utf-8"))
N=V["expected_count"]
RULE=V["diagnostic"]
LIST=[RULE,*V["compare"]]
FILES=(*rv.QFILES,"validation053.py","validation.yaml")
HELD=V["scene"]
ROOT=OUT/"validation"
require(V["draws"]==M["bootstrap"] and V["roles"]==V["groups"]+V["quantization"],"validation")


def meta(tag):
    return dict(identity(*FILES),normal_fit=data.digest(obs.path(V["fit"],"normal")),
                raw=data.digest(obs.path(HELD,tag)),stage=HELD,tag=tag)


def path(tag):
    return ROOT/(tag+".npz")


def model():
    d=obs.load(V["fit"])
    y=d["label"]
    x=cc.prepare(d,False)
    del d
    w,_=cc.pooled(x)
    h=cc.apply(x,w)
    del x
    return w,[cc.train_class(h[y==c]) for c in range(K["classes"])]


def calculate(raw,w,models):
    parts=[]
    b=V["runtime"]["chunk"]
    for i in range(0,len(raw["ids"]),b):
        x=cc.prepare({"j":raw["j"][i:i+b]},False)
        h=cc.apply(x,w)
        parts.append(np.stack([cc.score_class(h,m)["predicted"] for m in models],axis=1))
    costs=np.concatenate(parts)
    return dict(ids=raw["ids"],cost=costs)


def fill():
    fitted=None
    for t in V["roles"]:
        p=path(t)
        md=meta(t)
        if p.exists() and p.with_suffix(".json").exists():
            data.read_pack(p,md)
            continue
        if fitted is None:
            fitted=model()
            raw=obs.load(V["check"])
            test=rv.pack(V["check"],"normal","responsive")
            known=calculate(raw,*fitted)
            np.testing.assert_array_equal(known["ids"],test["ids"])
            np.testing.assert_allclose(known["cost"],test["cost"],rtol=1.e-7)
            print("recovered screening model",flush=True)
        d=calculate(obs.load(HELD,t),*fitted)
        data.store_pack(p,d,md)
        print("validated",t,len(d["ids"]),flush=True)


def inputs():
    panels={"calibration":read("calibration")}
    for tag in V["roles"]:
        panels[tag]=read(HELD,tag)
    ct.fill(panels,HELD,False)
    for tag,a in panels.items():
        if tag=="calibration":
            cost=rv.pack("calibration","normal","responsive")
        else:
            cost=data.read_pack(path(tag),meta(tag))
            complete=load(tag)
            index=positions(complete["ids"],a["ids"])
            require(complete["sampled"].sum()==len(index) and complete["sampled"][index].all(),"prior chips")
            for field in ("pred","gap","label","fold","scene","success"):
                np.testing.assert_array_equal(complete[field][index],a[field])
            if tag in V["quantization"]:
                q=load("q8_"+tag)
                np.testing.assert_array_equal(q["ids"][index],a["ids"])
                n=panels["normal"]
                np.testing.assert_array_equal(n["ids"],a["ids"])
                np.testing.assert_array_equal(n["label"],a["label"])
                ok=a["success"]&(a["pred"]!=a["label"])&(n["pred"]==a["label"])
                a["still"]=ok
                a["common"]=ok&(q["pred"][index]!=a["label"])
                a["restored"]=ok&~a["common"]
        np.testing.assert_array_equal(cost["ids"],a["ids"])
        q=cost["cost"]
        a["alternate"]=q.argmin(1)
        a[RULE]=rv.relative(q,a["pred"])
        np.testing.assert_array_equal(a[RULE]>1.,a["alternate"]!=a["pred"])
        if tag!="calibration":
            require(not set(a["scene"])&set(panels["calibration"]["scene"]),"overlap")
        require(len(set(a["scene"]))==len(a["scene"]) or tag=="calibration","one per scene")
    return panels


def reference(cal):
    count=(cal[RULE]>1).sum()
    require(count==N,"calibration changed")
    return {k:1. if k==RULE else match_count(cal[k],count) for k in LIST}


def splits(tag,a):
    ok=keep(tag,a)
    if tag in V["quantization"]:
        return dict(historical=ok,**{s:a[s] for s in ("still","common","restored")})
    y=a["pred"]==a["label"]
    return dict(all=ok,correct=y,wrong=~y)


def compare(items,limits):
    for tag,a in items.items():
        disagree=a["alternate"]!=a["pred"]
        base=a["gap"]>limits["gap"]
        for name,sel in splits(tag,a).items():
            n=sel.sum()
            if not n:
                continue
            for k,t in limits.items():
                h=a[k]>t
                yield dict(tag=tag,subset=name,method=k,threshold=t,n=n,hits=h[sel].sum(),rate=mean(h[sel]),
                           both=(h&disagree&sel).sum(),only_disagreement=(disagree&~h&sel).sum(),
                           only_other=(h&~disagree&sel).sum(),hit_outside_gap=(h&~base&sel).sum(),
                           alternate_correct=((a["alternate"]==a["label"])&sel).sum(),
                           runner_correct=((a["runner"]==a["label"])&sel).sum(),
                           median_gap=np.median(-a["gap"][sel]))


def guarded(items):
    for key in LIST:
        t=max(cut(items[k][key],V["rate"],False) for k in V["groups"])
        for tag in V["roles"]:
            a=items[tag]
            for group,sel in splits(tag,a).items():
                if not sel.any():
                    continue
                h=a[key][sel]>t
                if tag in V["groups"] and group=="all":
                    require(mean(h)<=V["rate"],"control rate")
                yield dict(method=key,threshold=t,tag=tag,subset=group,n=len(h),hits=h.sum(),rate=mean(h))


def ci(items,limits):
    """Paired, conditional on these thresholds; one chip per distinct scene in each comparison."""
    rng=np.random.default_rng(V["seed"])
    for t in V["roles"]:
        a=items[t]
        for group,sel in splits(t,a).items():
            if not sel.any():
                continue
            hit=(a[RULE][sel]>1).astype(int)
            w=rng.multinomial(len(hit),np.full(len(hit),1/len(hit)),size=V["draws"])/len(hit)
            for k in ["absolute",*V["compare"]]:
                z=hit if k=="absolute" else hit-(a[k][sel]>limits[k])
                lo,hi=np.quantile(w@z,V["bounds"])
                yield dict(tag=t,subset=group,reference=k,n=len(hit),delta=z.mean(),lo=lo,hi=hi)


def main():
    fill()
    a=inputs()
    lim=reference(a["calibration"])
    f=table("validation/same_budget",list(compare(a,lim)))
    g=table("validation/guarded",list(guarded(a)))
    table("validation/uncertainty",list(ci(a,lim)))
    for d in (f,g):
        v=d[d.subset.isin(["all","common","historical","still"])]
        print(v.pivot(index=["tag","subset","n"],columns="method",values="hits").to_string())


if __name__=="__main__":
    with threadpool_limits(V["runtime"]["threads"]):
        main()
