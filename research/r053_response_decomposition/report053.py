"""Evaluate frozen fold-2 scores. Keep continuous scores distinct from binary union rules."""
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import yaml

from common053 import (P, M, R, HERE, TAGS, data, mean, auc, cut, thresholds, require,
                       table, csv, read, keep, samples)
import contrast053 as ct
from confirm053 import H, ROLES, EXTRA, load, positions, C
from uncertainty048 import draw_thresholds, counts

A=yaml.safe_load((HERE/"analysis.yaml").read_text("utf-8"))
CFG=A["report"]
MATCH=A["match"]
ORD=A["normal_groups"]
BASE=H["control"]
PRIMARY=H["primary"]
RULES=A["compare_union"]
CHECK=CFG["verify_methods"]
SINGLE=A["single_pass"]
KEYS=list(dict.fromkeys([*ct.NEW,*H["refs"],*SINGLE,*A["additional"],*[s+"_scaled" for s in SINGLE]]))
require(ORD==P["ordinary"]==C["ordinary"] and set(CHECK)<=set(KEYS+RULES),"keys")
require(H["split_reference"] in RULES and MATCH["small"]==ct.Q["margin_reference"],"rules")


def calibration():
    d=read("calibration")
    x=ct.load("calibration")
    np.testing.assert_array_equal(d["ids"],x["ids"])
    np.testing.assert_array_equal(d["pred"],x["z"].argmax(1))
    d.update({key:x[key] for key in [*ct.NEW,"z"]})
    d["kernel_all_random_share"]=d["kernel_all_random"]/d["kernel_all_total"]
    return d


def augment(a):
    for key in SINGLE:
        if key in a:
            require((a[key]>=0).all(),"nonnegative reference")
            a[key+"_scaled"]=a[key]*a["isotropic_only"]
    a["maxprob"]=softmax(a["z"].astype(float),axis=1).max(1)
    return a


def records():
    items={"calibration":augment(calibration())}
    for tag in ROLES+EXTRA:
        a=items[tag]=augment(load(tag))
        require(not set(a["scene"])&set(items["calibration"]["scene"]),"calibration leakage")
        require((a["fold"]==C["fold"]).all(),tag+" fold")
        keys=KEYS if tag in ROLES else CHECK
        require(all(np.isfinite(a[k]).all() for k in keys if k not in RULES),tag)
        if tag=="external":
            continue
        n=items["normal"]
        ix=positions(n["ids"],a["ids"])
        for k in ("label","scene","fold"):
            np.testing.assert_array_equal(a[k],n[k][ix])
        if tag.startswith("q8_"):
            ref=items[tag[3:]]
            for k in ("success","ids"):
                np.testing.assert_array_equal(ref[k],a[k])
        if tag in TAGS:
            ok=a["success"]
            require(ok.sum()==C["success"][TAGS.index(tag)],tag+" count")
            require(np.all(n["historical_pred"][ix][ok]==a["label"][ok]) and
                    np.all(a["historical_pred"][ok]!=a["label"][ok]),tag+" success")
    return items


def proportions(method):
    rate=M["fpr"][0]
    if method=="fixed":
        return rate,None
    if method=="equal":
        return rate/2,rate/2
    require(method=="small","union")
    return rate-ct.Q["small_tail"],ct.Q["small_tail"]


def limits(cal,k):
    if k in RULES:
        a,b=proportions(k)
        return cut(cal[BASE],a),-MATCH["small"] if b is None else cut(cal["gap"],b)
    return thresholds(cal,k)


def alarms(a,k,lim):
    t,q=lim
    if k in RULES:
        # Each budget split defines only one binary operating point.
        return (a[BASE]>t)|(a["gap"]>q),None
    return a[k]>t,a[k]>q


def stats(scene,mask,out):
    h,u=out
    idx=scene[mask]
    flags=h[mask]
    _,inv=np.unique(idx,return_inverse=True)
    scene_scores=np.bincount(inv,flags)/np.bincount(inv) if len(idx) else []
    return dict(n=len(idx),scenes=len(scene_scores),hits=flags.sum(),rate=mean(flags),
                scene_rate=mean(scene_scores),hits1=np.nan if u is None else u[mask].sum(),
                rate1=np.nan if u is None else mean(u[mask]))


def controls(items,lim):
    classes=data.manifest()["class_names"]
    for t in ORD+H["extra_controls"]:
        a=items[t]
        valid=np.ones(len(a["ids"]),bool)
        correct=a["label"]==a["pred"]
        sets={"all":valid}
        if t in ("normal","external"):
            sets.update({classes[i]:a["label"]==i for i in np.unique(a["label"])})
        if t=="external":
            sets.update({"serial_"+str(s):a["serial"]==s for s in np.unique(a["serial"])})
        if "sampled" in a:
            sets["remaining"]=~a["sampled"]
        for k,v in lim.items():
            if k not in RULES and k not in a:
                continue
            out=alarms(a,k,v)
            for label,mask in sets.items():
                for res,take in (("all",mask),("correct",mask&correct),("wrong",mask&~correct)):
                    yield dict(tag=t,method=k,group=label,outcome=res,**stats(a["scene"],take,out))


def retained(n,a,ix):
    return a["success"]&(n["pred"][ix]==a["label"])&(a["pred"]!=a["label"])


def cells(items,lim):
    n=items["normal"]
    for t in TAGS:
        a=items[t]
        ix=positions(n["ids"],a["ids"])
        ok=a["success"]
        unchanged=(n["historical_pred"][ix]==a["label"])&(a["historical_pred"]==a["label"])
        sets={"success":ok,"remaining":ok&~a["sampled"],"still_wrong":retained(n,a,ix),
              "both_correct":unchanged,"high":ok&(a["maxprob"]>=MATCH["confidence"]),
              "small_gap":ok&(-a["gap"]<MATCH["small"]),"other_gap":ok&(-a["gap"]>=MATCH["small"])}
        for k,v in lim.items():
            out=alarms(a,k,v)
            before=alarms(n,k,v)[0][ix]
            score=auc(a[k][ok],n[k][ix]) if k not in RULES else np.nan
            for label,use in sets.items():
                yield dict(tag=t,method=k,status=label,negative_n=len(ix),normal=mean(before),
                           auc=score if label=="success" else np.nan,
                           before=(before&use).sum(),new=(~before&out[0]&use).sum(),
                           lost=(before&~out[0]&use).sum(),**stats(a["scene"],use,out))


def summary(control,cases,lim):
    for k,(t,q) in lim.items():
        c=control[(control.method==k)&(control.group=="all")&(control.outcome=="all")].set_index("tag")
        d=cases[cases.method==k]
        s=d[d.status=="success"].set_index("tag").loc[TAGS]
        r=d[d.status=="remaining"]
        v=d[d.status=="still_wrong"]
        yield dict(method=k,threshold=t,threshold1=q if k not in RULES else np.nan,
                   max_gap=-q if k in RULES else np.nan,success=s.n.sum(),hits=s.hits.sum(),
                   auc=s.auc.mean(),tpr=s.rate.mean(),tpr1=s.rate1.mean(),scene_tpr=s.scene_rate.mean(),
                   remaining_n=r.n.sum(),remaining=r.rate.mean(),kept_n=v.n.sum(),kept=v.rate.mean(),
                   six=s.rate.iloc[:6].mean(),auc_six=s.auc.iloc[:6].mean(),
                   b4=s.rate.iloc[:3].mean(),b8=s.rate.iloc[3:6].mean(),
                   cw=s.rate.iloc[-2],deepfool=s.rate.iloc[-1],**c.rate.to_dict(),
                   **{"fp_"+m:int(z) for m,z in c.hits.items()})


def compare(items,lim):
    for t in ROLES+H["extra_controls"]:
        a=items[t]
        use=keep(t,a)
        small=-a["gap"]<MATCH["small"]
        top=a["maxprob"]>=MATCH["confidence"]
        for k in CHECK:
            h=alarms(a,k,lim[k])[0]
            for other in (BASE,H["split_reference"],"isotropic","directional_removed"):
                if k==other:
                    continue
                ref=alarms(a,other,lim[other])[0]
                extra=h&~ref&use
                yield dict(tag=t,method=k,reference=other,n=use.sum(),hits=(h&use).sum(),
                           ref=(ref&use).sum(),both=(h&ref&use).sum(),extra=extra.sum(),
                           lost=(~h&ref&use).sum(),small=(small&use).sum(),
                           extra_small=(extra&small).sum(),extra_high=(extra&top).sum(),
                           extra_wrong=(extra&(a["label"]!=a["pred"])).sum())


def compare_thresholds(items):
    screen=csv("contrast/screen_summary").set_index("method")
    for k in KEYS:
        limits={g:cut(items[g][k],M["fpr"][0],False) for g in ORD}
        choices={"normal_only":limits["normal"],"all_four":max(limits.values())}
        if k in screen.index:
            choices["screen_transfer"]=screen.loc[k,"scan_threshold"]
        for rule,t in choices.items():
            fp={g:mean(items[g][k]>t) for g in ORD}
            tp={g:mean(items[g][k][items[g]["success"]]>t) for g in TAGS}
            require(rule=="screen_transfer" or (fp["normal"]<=M["fpr"][0] and
                    (rule=="normal_only" or max(fp.values())<=M["fpr"][0])),"descriptive FPR")
            yield dict(method=k,rule=rule,threshold=t,average=mean(list(tp.values())),
                       six=mean([tp[g] for g in TAGS[:6]]),worst=max(fp.values()),**tp,**fp)


def quantization(items,lim):
    n=items["normal"]
    for tag in H["quantized"]:
        a=items[tag]
        b=items["q8_"+tag]
        ix=positions(n["ids"],a["ids"])
        kept=retained(n,a,ix)
        common=kept&(b["pred"]!=b["label"])
        ok=a["success"]
        for k,v in lim.items():
            if k not in RULES and k not in b:
                continue
            before=alarms(a,k,v)[0]
            after=alarms(b,k,v)[0]
            for subset,mask in (("common",common),("historical",ok),("restored",kept&~common)):
                def margin(x):
                    return np.median(-x["gap"][mask]) if mask.any() else np.nan
                yield dict(tag=tag,method=k,subset=subset,success=ok.sum(),kept=kept.sum(),
                           n=mask.sum(),scenes=len(set(a["scene"][mask])),
                           before=(before&mask).sum(),after=(after&mask).sum(),
                           before_rate=mean(before[mask]),after_rate=mean(after[mask]),
                           lost=(before&~after&mask).sum(),extra=(after&~before&mask).sum(),
                           gap_before=margin(a),gap_after=margin(b),
                           small_before=(-a["gap"][mask]<MATCH["small"]).sum(),
                           small_after=(-b["gap"][mask]<MATCH["small"]).sum())


def union_draws(a,idx,w,sel,limits):
    """Draw both cutoffs on the same calibration scenes. Bootstrap paired flags in blocks."""
    t,q=limits
    x,g=a[BASE][sel],a["gap"][sel]
    hits,size=np.empty(len(w)),np.empty(len(w))
    step=CFG["union_batch"]
    for i in range(0,len(w),step):
        sl=slice(i,i+step)
        mass=w[sl][:,idx]
        h=(x>t[sl,None])|(g>q[sl,None])
        hits[sl]=(h*mass).sum(1)
        size[sl]=mass.sum(1)
    return hits,size


def intervals(items):
    rng=np.random.default_rng(H["seed"])
    n,cal=items["normal"],items["calibration"]
    gi,w=samples(n,rng)
    ci,u=samples(cal,rng)
    ei,v=samples(items["external"],rng)
    by_tag={}
    for t in ROLES+H["extra_controls"]:
        a=items[t]
        sel=keep(t,a)
        if t=="external":
            by_tag[t]=(ei[sel],v,sel)
        else:
            ix=positions(n["ids"],a["ids"])
            by_tag[t]=(gi[ix][sel],w,sel)
    def draw(k,tail=M["fpr"][0]):
        return draw_thresholds(cal[k],ci,u,tail)
    results={}
    for k in CHECK:
        if k in RULES:
            p,q=proportions(k)
            limits=draw(BASE,p),draw("gap",q) if q is not None else np.full(len(u),-MATCH["small"])
        else:
            limits=draw(k)
        values=results[k]={}
        for t,(index,weight,sel) in by_tag.items():
            a=items[t]
            if k in RULES:
                h,s=union_draws(a,index,weight,sel,limits)
            else:
                h,s=counts(a[k][sel],index,weight,limits)
            require((s>0).all(),"empty bootstrap group")
            values[t]=h/s
        for group,tags in (("average",TAGS),("six",TAGS[:6]),("two",TAGS[-2:])):
            values[group]=np.mean([values[t] for t in tags],axis=0)
    for k,values in results.items():
        refs=[other for other in CHECK if other!=k] if k in (PRIMARY,H["split_reference"]) else []
        for ref in ["absolute",*refs]:
            for tag,series in values.items():
                x=series if ref=="absolute" else series-results[ref][tag]
                lo,hi=np.quantile(x,CFG["confidence_bounds"])
                yield dict(method=k,reference=ref,tag=tag,lo=lo,hi=hi)


def main():
    items=records()
    lim={k:limits(items["calibration"],k) for k in KEYS+RULES}
    c=table("complete/controls",list(controls(items,lim)))
    a=table("complete/cells",list(cells(items,lim)))
    s=table("complete/summary",list(summary(c,a,lim)))
    print(s.set_index("method").loc[CFG["show"],["auc","tpr","tpr1","six","cw","deepfool",
          "normal","external","gaussian4","speckle"]].mul(100).round(2).to_string(),flush=True)
    table("complete/thresholds",list(compare_thresholds(items)))
    table("complete/increment",list(compare(items,lim)))
    union=table("complete/union",list(ct.union({k:items[k] for k in ["calibration",*ROLES,*H["extra_controls"]]})))
    for k in RULES:
        for t in ROLES:
            block=a if t in TAGS else c
            rows=block[(block.tag==t)&(block.method==k)]
            y=rows[rows.status=="success"] if t in TAGS else rows[(rows.group=="all")&(rows.outcome=="all")]
            np.testing.assert_array_equal(y.rate.values,union[(union.tag==t)&(union.scheme==k)].rate.values)
    q=table("complete/quantization",list(quantization(items,lim)))
    print(q[(q.subset=="common")&q.method.isin([PRIMARY,BASE,H["split_reference"]])][
            ["tag","method","kept","n","before","after","gap_before","gap_after"]].round(5).to_string(index=False))
    d=table("complete/intervals",list(intervals(items)))
    print(d[(d.method==PRIMARY)&(d.tag=="average")].round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
