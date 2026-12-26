"""Keep the disagreement event, matched calibration tails and equality-of-FPR scans separate."""
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import M, table, auc, mean, cut, require, read, csv, samples
import confirm053 as full
import errors053 as er
import validation053 as val
import contrast053 as ct
from disagreement053 import match_count

X=er.X
GROUPS=val.V["groups"]
TYPES=val.V["quantization"]
KEYS=X["methods"]
RULE=val.RULE
CAL=er.CAL
B=X["bootstrap"]
CONFLICT=dict(zip(X["conflicts"],("cost","feature","linear"),strict=True))


def items():
    a={CAL:read("calibration")}
    ct.fill(a,"held",False)
    for t in er.ROLES:
        a[t]=full.load(t)
    for t,d in a.items():
        scores=er.load(t)
        np.testing.assert_array_equal(d["ids"],scores["ids"])
        for k,v in scores.items():
            if k!="ids":
                require(k not in d,"score overlap")
                d[k]=v
        if t!="calibration":
            require(not set(d["scene"])&set(a[CAL]["scene"]),"calibration leakage")
        for k,name in CONFLICT.items():
            z=d[name].argmin(1)
            np.testing.assert_array_equal(d[k]>1,z!=d["pred"])
        if t not in (CAL,"normal","external"):
            base=t.removeprefix("q8_")
            u=a[base]
            q=a["q8_"+base]
            n=a["normal"]
            ix=full.positions(n["ids"],d["ids"])
            for field in ("scene","label","ids"):
                np.testing.assert_array_equal(u[field],q[field])
                np.testing.assert_array_equal(u[field],n[field][ix])
            old=u["success"]
            sel=old&(u["pred"]!=u["label"])&(n["pred"][ix]==u["label"])
            d["still"]=sel
            d["common"]=sel&(q["pred"]!=q["label"])
            d["restored"]=sel&~d["common"]
            d["paired"]=ix
    return a


def limits(cal):
    require((cal[RULE]>1).sum()==val.N,"disagreements on calibration")
    for key in KEYS:
        if key in CONFLICT:
            yield "different_class",key,1.
        # Threshold one is the actual conflict event. A calibrated order statistic can
        # give the very same count on fold 1 but much higher false positives on fold 2.
        empirical=match_count(cal[key],val.N)
        if key==RULE:
            yield "same_count_order",key,empirical
        yield "same_count",key,1. if key==RULE else empirical
        yield "5pct",key,cut(cal[key],M["fpr"][0])


def sub(t,a):
    if t in (*GROUPS,CAL):
        ok=a["pred"]==a["label"]
        return dict(all=np.ones_like(ok),correct=ok,wrong=~ok)
    return dict(historical=a["success"],still=a["still"],common=a["common"],restored=a["restored"])


def outcomes(a):
    cal=a[CAL]
    normal=a["normal"]
    for scheme,k,t in limits(cal):
        for tag,d in a.items():
            score=d[k]
            flag=score>t
            original=normal[k][d["paired"]]>t if "paired" in d else None
            ref=d[RULE]>1
            for status,mask in sub(tag,d).items():
                if not mask.any():
                    continue
                overlap=(mask&flag&ref).sum()
                yield dict(scheme=scheme,tag=tag,subset=status,method=k,threshold=t,
                           cal_fp=(cal[k]>t).sum(),n=mask.sum(),scenes=len(set(d["scene"][mask])),
                           hits=flag[mask].sum(),rate=mean(flag[mask]),overlap=overlap,
                           conflict_only=(mask&ref&~flag).sum(),only_other=(mask&flag&~ref).sum(),
                           original=np.nan if original is None else original[mask].sum(),
                           new_hit=np.nan if original is None else (~original&mask&flag).sum())


def class_choice(a):
    for tag,d in a.items():
        y=d["label"]
        correct=d["pred"]==y
        for key,kind in CONFLICT.items():
            alternative=d[kind].argmin(1)
            fixed=alternative==y
            diff=alternative!=d["pred"]
            for s,sel in sub(tag,d).items():
                if not sel.any():
                    continue
                yield dict(tag=tag,subset=s,method=key,n=sel.sum(),classifier=(sel&correct).sum(),
                           alternate=(sel&fixed).sum(),changed=(sel&diff).sum(),
                           corrected=(sel&~correct&fixed).sum(),spoiled=(sel&correct&~fixed).sum(),
                           different_wrong=(sel&~correct&~fixed&diff).sum(),both_wrong=(sel&~correct&~fixed).sum())


def hard(a):
    for tag in [*TYPES,*["q8_"+t for t in TYPES]]:
        d=a[tag]
        for status in ("still","common"):
            if tag.startswith("q8_") and status!="common":
                continue
            for name in GROUPS:
                ref=a[name]
                valid=ref["pred"]==ref["label"]
                neg={"all":np.ones_like(valid),"correct":valid,"wrong":~valid}
                if name=="normal":
                    inside=np.zeros_like(valid)
                    inside[d["paired"]]=True
                    neg.update(covered=inside,covered_wrong=inside&~valid)
                for kind,mask in neg.items():
                    for k in KEYS:
                        x=d[k][d[status]]
                        y=ref[k][mask]
                        yield dict(tag=tag,subset=status,reference=name,outcome=kind,method=k,
                                   positive=len(x),negative=len(y),auroc=auc(x,y),
                                   pos_median=np.median(x),neg_median=np.median(y))


def control_bound(a):
    for key in KEYS:
        threshold=max(cut(a[t][key],M["fpr"][0],False) for t in GROUPS)
        for tag,d in a.items():
            if tag==CAL:
                continue
            for status,mask in sub(tag,d).items():
                if not mask.any():
                    continue
                h=d[key][mask]>threshold
                yield dict(tag=tag,method=key,threshold=threshold,subset=status,
                           n=len(h),hits=h.sum(),rate=mean(h))


def transferred(a):
    # Use the existing four-control cutoffs. These only depend on the old screen.
    r=csv("rivals/screen").set_index("method")
    c=csv("contrast/screen_summary").set_index("method")
    for key in KEYS:
        if key=="feature_class":
            continue
        old={RULE:"rival_ratio","linear_class":"head_rival"}.get(key,key)
        vals=r if old in r.index else c
        t=vals.loc[old,"scan_threshold"]
        for tag,d in a.items():
            if tag==CAL:
                continue
            for status,mask in sub(tag,d).items():
                if not mask.any():
                    continue
                h=d[key][mask]>t
                yield dict(tag=tag,method=key,threshold=t,subset=status,n=len(h),hits=h.sum(),rate=mean(h))


def sample_interval(a):
    """One paired draw per acquisition scene; keep the thresholds fixed throughout."""
    require(B["draws"]==M["bootstrap"],"draws")
    rng=np.random.default_rng(B["seed"])
    draws={k:samples(a[k],rng) for k in GROUPS}
    cal=a[CAL]
    for tag,d in a.items():
        if tag==CAL:
            continue
        group=tag if tag in GROUPS else "normal"
        order,w=draws[group]
        if tag not in GROUPS:
            order=order[d["paired"]]
        for status,mask in sub(tag,d).items():
            if not mask.any():
                continue
            idx=order[mask]
            size=w@np.bincount(idx,minlength=w.shape[1]).astype(np.int32)
            valid=size>0
            conflict=(d[RULE][mask]>1.).astype(int)
            for k in ["absolute",*X["compare"]]:
                val0=conflict if k=="absolute" else conflict-(d[k][mask]>match_count(cal[k],val.N))
                per_scene=np.bincount(idx,val0,minlength=w.shape[1])
                stat=(w@per_scene)[valid]/size[valid]
                low,high=np.quantile(stat,B["bounds"])
                yield dict(tag=tag,subset=status,n=len(idx),reference=k,valid=valid.sum(),
                           delta=val0.mean(),lo=low,hi=high)


def main():
    a=items()
    base=table("errors/counts",list(outcomes(a)))
    tab=table("errors/alternatives",list(class_choice(a)))
    sep=table("errors/separation",list(hard(a)))
    guard=table("errors/equal_fpr",list(control_bound(a)))
    table("errors/transfer",list(transferred(a)))
    table("errors/intervals",list(sample_interval(a)))
    for u in [base[base.scheme=="same_count"],guard]:
        r=u[u.subset.isin(["all","wrong","still","common"])]
        print(r.pivot(index=["tag","subset","n"],columns="method",values="hits").to_string())
    print(tab[(tab.method==RULE)&tab.subset.isin(["common","all","wrong","still"])].to_string(index=False))
    print(sep[(sep.method==RULE)&sep.outcome.isin(["all","wrong"])].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(X["threads"]):
        main()
