"""Recompute the conditional error and transfer comparisons independently from frozen per-class costs."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common053 import M, data, require, csv
from coverage052 import positions
from error_report053 import items, RULE, CAL, GROUPS, CONFLICT
import errors053 as er
import validation053 as val
import confirm053 as full

same=np.testing.assert_array_equal
close=np.testing.assert_allclose


def groups(a,n,tag):
    wrong=a["pred"]!=a["label"]
    if tag in (*GROUPS,CAL):
        return dict(all=np.ones_like(wrong),wrong=wrong,correct=~wrong)
    true,quant,idx=n
    ok=(true["pred"]!=true["label"])&true["success"]&idx
    common=ok&(quant["pred"]!=true["label"])
    return dict(historical=true["success"],still=ok,common=common,restored=ok&~common)


def decisions(all_items):
    alt=csv("errors/alternatives")
    limits=csv("errors/counts")
    detail=csv("errors/separation")
    cal=all_items[CAL]
    n=all_items["normal"]
    folds={}
    for t,d in all_items.items():
        link=None
        if t not in (*GROUPS,CAL):
            ref=t.removeprefix("q8_")
            u,q=all_items[ref],all_items["q8_"+ref]
            ix=positions(n["ids"],d["ids"])
            link=(u,q,n["pred"][ix]==d["label"])
            same(n["scene"][ix],d["scene"])
            same(q["ids"],u["ids"])
        folds[t]=groups(d,link,t)
        for name,field in CONFLICT.items():
            costs=d[field]
            best=np.argsort(costs,axis=1)[:,:2]
            i=np.arange(len(costs))
            idx=np.where(best[:,0]==d["pred"],best[:,1],best[:,0])
            close(d[name],costs[i,d["pred"]]/costs[i,idx],rtol=1.e-12)
        if t!=CAL:
            m=data.read(er.path(t).with_suffix(".json"))
            require(m["images"]==data.read(full.path(t).with_suffix(".json"))["images"],"source "+t)
        if t in val.V["roles"]:
            panel=data.read_pack(val.path(t),val.meta(t))
            ix=positions(d["ids"],panel["ids"])
            same(d["cost"][ix],panel["cost"])
    for r in alt.itertuples():
        d=all_items[r.tag]
        mask=folds[r.tag][r.subset]
        own=d[CONFLICT[r.method]].argmin(1)
        diff=own!=d["pred"]
        good=d["pred"]==d["label"]
        fixed=d["label"]==own
        same([r.n,r.classifier,r.alternate,r.changed,r.corrected,r.spoiled,r.different_wrong],
             [mask.sum(),(mask&good).sum(),(mask&fixed).sum(),(mask&diff).sum(),
              (mask&~good&fixed).sum(),(mask&good&~fixed).sum(),(mask&~good&~fixed&diff).sum()])
    for r in limits.itertuples():
        d=all_items[r.tag]
        mask=folds[r.tag][r.subset]
        v=cal[r.method]
        if r.scheme=="different_class" or (r.method==RULE and r.scheme=="same_count"):
            t=1.
        elif r.scheme in ("same_count","same_count_order"):
            t=sorted(v,reverse=True)[val.N]
        else:
            require(r.scheme=="5pct","unknown rule")
            t=sorted(v)[int(np.ceil((1-M["fpr"][0])*(len(v)+1)))-1]
        close(t,r.threshold,rtol=1.e-13)
        flag=d[r.method]>t
        conflict=d["cost"].argmin(1)!=d["pred"]
        same([r.cal_fp,r.n,r.hits,r.overlap,r.conflict_only,r.only_other],
             [(v>t).sum(),mask.sum(),flag[mask].sum(),(mask&flag&conflict).sum(),
              (mask&~flag&conflict).sum(),(mask&flag&~conflict).sum()])
        if r.tag not in (*GROUPS,CAL):
            prev=n[r.method][d["paired"]]>t
            same([r.original,r.new_hit],[prev[mask].sum(),(mask&flag&~prev).sum()])
    for r in detail.itertuples():
        d=all_items[r.tag]
        ref=all_items[r.reference]
        pos=folds[r.tag][r.subset]
        covered=r.outcome.startswith("covered")
        valid=folds[r.reference][{"covered":"all","covered_wrong":"wrong"}.get(r.outcome,r.outcome)]
        if covered:
            valid=valid&np.isin(ref["ids"],d["ids"])
        x,y=d[r.method][pos],ref[r.method][valid]
        same([r.positive,r.negative],[len(x),len(y)])
        close(r.auroc,roc_auc_score(np.r_[np.ones(len(x)),np.zeros(len(y))],np.r_[x,y]),rtol=1.e-12)
    for key in ("equal_fpr","transfer"):
        rows=csv("errors/"+key)
        old=csv("rivals/screen").set_index("method")
        also=csv("contrast/screen_summary").set_index("method")
        for r in rows.itertuples():
            if key=="equal_fpr":
                t=max(sorted(all_items[tag][r.method],reverse=True)[int(len(all_items[tag]["ids"])*M["fpr"][0])]
                      for tag in GROUPS)
            else:
                col={RULE:"rival_ratio","linear_class":"head_rival"}.get(r.method,r.method)
                t=(old if col in old.index else also).loc[col,"scan_threshold"]
            close(t,r.threshold)
            sel=folds[r.tag][r.subset]
            same([r.n,r.hits],[sel.sum(),(all_items[r.tag][r.method][sel]>t).sum()])
    return dict(by_label=len(alt),error_rates=len(limits),error_auc=len(detail)),folds


def pairs(d,masks):
    f=csv("errors/hard")
    n=d["normal"]
    for r in f.itertuples():
        a=d[r.tag]
        ix=positions(n["ids"],a["ids"])
        negative=ix[n["pred"][ix]!=n["label"][ix]]
        pos=np.flatnonzero(masks[r.tag][r.subset])
        base=np.ones((len(pos),len(negative)),bool)
        if r.match in ("true_class","same_confusion","confusion_other_scene"):
            base&=a["label"][pos,None]==n["label"][negative]
        if r.match in ("predicted_class","same_confusion","confusion_other_scene"):
            base&=a["pred"][pos,None]==n["pred"][negative]
        if r.match=="confusion_other_scene":
            base&=a["scene"][pos,None]!=n["scene"][negative]
        i,j=np.nonzero(base)
        same([r.n,r.neg,r.positives,r.negatives,r.pairs],
             [len(pos),len(negative),len(set(i)),len(set(j)),len(i)])
        delta=a[r.method][pos[i]]-n[r.method][negative[j]]
        counts=np.bincount(i)
        hit=np.bincount(i,.5+.5*np.sign(delta))
        valid=counts>0
        close([r.auc,r.equal_case],[hit.sum()/len(i),np.mean(hit[valid]/counts[valid])],rtol=1.e-11)
    return len(f)


def check():
    d=items()
    stats,masks=decisions(d)
    stats["class_matched"]=pairs(d,masks)
    earlier=csv("validation/same_budget")
    for r in earlier.itertuples():
        a=d[r.tag]
        sel=masks[r.tag][r.subset].copy()
        if r.tag!=CAL:
            sel&=a["sampled"]
        x=a[r.method][sel]
        t=1. if r.method==RULE else sorted(d[CAL][r.method],reverse=True)[val.N]
        close(t,r.threshold)
        same([len(x),(x>t).sum()],[r.n,r.hits])
    stats["validation"]=len(earlier)
    v=csv("complete/vehicle_groups")
    meta=data.external_records()
    y=d["external"]
    ix=y["ids"]
    n=d["normal"]
    labels=np.array(data.manifest()["class_names"])
    same_class=set(zip(n["scene"],n["label"]))
    for r in v.itertuples():
        ref=n if r.group=="seen" else y
        sel=labels[ref["label"]]==r.label
        if r.group in ("same_scene","other_scene"):
            same_group=np.array([(s,c) in same_class for s,c in zip(y["scene"],y["label"])])
            sel&=same_group if r.group=="same_scene" else ~same_group
        elif r.group!="seen":
            sel&=np.array([meta[i]["group"]==r.group for i in ix])
        if r.method=="small":
            u=csv("complete/summary").set_index("method").loc["small"]
            flag=(ref["kernel_all_share"]>u.threshold)|(-ref["gap"]<u.max_gap)
        else:
            t=sorted(d[CAL][r.method])[int(np.ceil((1-M["fpr"][0])*(len(d[CAL]["label"])+1)))-1]
            flag=ref[r.method]>t
        same([r.n,r.fp,r.correct_fp],[sel.sum(),flag[sel].sum(),(sel&flag&(ref["pred"]==ref["label"])).sum()])
    return dict(stats,vehicle_groups=len(v))
