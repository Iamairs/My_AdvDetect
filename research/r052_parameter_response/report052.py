"""All available chips in fold 2. Keep the first basis and original calibration unchanged."""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common052 import R, TAGS, data, E, require, fingerprint, table
from coverage052 import C, KEYS, ROLES, DEST, load, positions, read, select, data_for
from evaluate051 import thresholds, mean, samples, cut
from diagnose051 import auc
from uncertainty048 import draw_thresholds, counts
from audit052 import threshold, csv


def scene_mean(flags,groups):
    if len(groups)==0:
        return np.nan
    _,index=np.unique(groups,return_inverse=True)
    return np.mean(np.bincount(index,flags)/np.bincount(index))


def rates(a,key,keep,t,q):
    s=a[key][keep]
    scenes=a["scene"][keep]
    return dict(n=len(s),scenes=len(set(scenes)),alerts=(s>t).sum(),rate=mean(s>t),
                scene_rate=scene_mean(s>t,scenes),alerts1=(s>q).sum(),rate1=mean(s>q))


def reference():
    cal=read("calibration")
    v=select(cal)
    return dict(cal,**v)


def validate(tag,a,cal,normal):
    require(len(a["ids"])==C["n"][tag] and (a["fold"]==C["fold"]).all(),tag)
    require(not set(a["scene"])&set(cal["scene"]),tag+" calibration leakage")
    sampled=read("held",tag)
    ix=positions(a["ids"],sampled["ids"])
    require(a["sampled"].sum()==len(ix) and a["sampled"][ix].all(),tag)
    for k,x in {**sampled,**select(sampled)}.items():
        if k in a:
            np.testing.assert_array_equal(a[k][ix],x,err_msg=tag+" "+k)
    if normal is not None:
        raw,ctx=data_for(tag,normal)
        require(fingerprint(raw)==data.read((DEST/tag).with_suffix(".json"))["images"],tag)
        for k,v in ctx.items():
            np.testing.assert_array_equal(v,a[k])
    if tag=="external":
        train={r["target_serial"] for r in data.records()["fit"]}
        require(not train&set(a["serial"]),"external identity")
    if tag in TAGS:
        require(a["success"].sum()==C["success"][TAGS.index(tag)],tag+" success")
    require(all(np.isfinite(a[k]).all() for k in KEYS), tag+" finite scores")


def ordinary(items,cal):
    classes=np.asarray(data.manifest()["class_names"])
    for tag in C["ordinary"]:
        a=items[tag]
        correct=a["pred"]==a["label"]
        sets={"all":np.ones_like(correct),"remaining":~a["sampled"]}
        if tag in ("normal","external"):
            sets.update({classes[i]:a["label"]==i for i in np.unique(a["label"])})
        if tag=="external":
            sets.update({"serial_"+s:a["serial"]==s for s in np.unique(a["serial"])})
        for key in KEYS:
            limits=thresholds(cal,key)
            for group,mask in sets.items():
                for outcome,use in (("all",mask),("correct",mask&correct),("wrong",mask&~correct)):
                    yield dict(tag=tag,method=key,group=group,outcome=outcome,**rates(a,key,use,*limits))


def attacks(items,cal):
    n=items["normal"]
    for tag in TAGS:
        a=items[tag]
        ix=positions(n["ids"],a["ids"])
        for k in ("label","scene","fold"):
            np.testing.assert_array_equal(a[k],n[k][ix])
        initial=n["historical_pred"][ix]==a["label"]
        wrong=a["historical_pred"]!=a["label"]
        ok=a["success"]
        require((initial[ok]&wrong[ok]).all(),tag)
        kept=ok & (n["pred"][ix]==a["label"]) & (a["pred"]!=a["label"])
        for key in KEYS:
            t,q=thresholds(cal,key)
            p,neg=a[key][ok],n[key][ix]
            y=np.r_[np.ones(len(p)),np.zeros(len(neg))]
            score=roc_auc_score(y,np.r_[p,neg])
            np.testing.assert_allclose(score,auc(p,neg),atol=1e-12)
            for status,mask in (("success",ok),("remaining",ok&~a["sampled"]),("still_wrong",kept),
                                ("initial_and_final_correct",initial&~wrong)):
                paired=neg[mask]>t
                after=a[key][mask]>t
                yield dict(method=key,tag=tag,status=status,negative_n=len(neg),
                           auc=score if status=="success" else np.nan,normal=mean(neg>t),
                           original_alerts=paired.sum(),new_alerts=(after&~paired).sum(),
                           resolved=(paired&~after).sum(),
                           **rates(a,key,mask,t,q))


def summary(controls,cells,cal):
    for key in KEYS:
        t,q=thresholds(cal,key)
        np.testing.assert_allclose([t,q],[threshold(cal[key],s) for s in E["fpr"]],rtol=1e-12)
        c=controls[(controls.method==key)&(controls.group=="all")&(controls.outcome=="all")].set_index("tag")
        rows=cells[cells.method==key]
        a=rows[rows.status=="success"].set_index("tag").loc[TAGS]
        r=rows[rows.status=="remaining"]
        kept=rows[rows.status=="still_wrong"]
        yield dict(method=key,threshold=t,threshold1=q,success=a.n.sum(),hits=a.alerts.sum(),
                   auc=a.auc.mean(),tpr=a.rate.mean(),tpr1=a.rate1.mean(),scene_tpr=a.scene_rate.mean(),
                   remaining_n=r.n.sum(),remaining=r.rate.mean(),kept_n=kept.n.sum(),kept=kept.rate.mean(),
                   six=a.rate.iloc[:6].mean(),auc_six=a.auc.iloc[:6].mean(),
                   b4=a.rate.iloc[:3].mean(),b8=a.rate.iloc[3:6].mean(),
                   cw=a.rate.iloc[-2],deepfool=a.rate.iloc[-1],
                   **c.rate.to_dict(),**{"fp_"+k:int(v) for k,v in c.alerts.items()})


def equal_fpr(items):
    """Descriptive only. Bound false positives within each group using a single threshold."""
    for key in KEYS:
        groups=C["ordinary"]
        limits={g:cut(items[g][key],E["fpr"][0],False) for g in groups}
        for rule,t in (("original_only",limits["normal"]),("all_four",max(limits.values()))):
            f={g:mean(items[g][key]>t) for g in groups}
            tp={g:mean(items[g][key][items[g]["success"]]>t) for g in TAGS}
            require(f["normal"]<=E["fpr"][0] and
                    (rule=="original_only" or max(f.values())<=E["fpr"][0]),"descriptive ROC")
            yield dict(method=key,rule=rule,threshold=t,average=mean(list(tp.values())),
                       six=mean([tp[g] for g in TAGS[:6]]),**tp,**f)


def transfer(items):
    """Apply the four-group cutoffs chosen on screen scenes, without looking at target scores."""
    screen=csv("screen/four_groups").set_index("method")
    for key in KEYS:
        t=screen.loc[key,"threshold"]
        f={g:mean(items[g][key]>t) for g in C["ordinary"]}
        tp={g:mean(items[g][key][items[g]["success"]]>t) for g in TAGS}
        yield dict(method=key,threshold=t,average=mean(list(tp.values())),worst=max(f.values()),
                   six=mean([tp[g] for g in TAGS[:6]]),**tp,**f)


def intervals(items,cal):
    rng=np.random.default_rng(E["seed"])
    order,weights=samples(items["normal"],rng)
    cid,cw=samples(cal,rng)
    ext,ew=samples(items["external"],rng)
    for key in KEYS:
        limits=draw_thresholds(cal[key],cid,cw,E["fpr"][0])
        stats={}
        for tag in ROLES:
            a=items[tag]
            if tag=="external":
                gi,w,values=ext,ew,a[key]
            else:
                sel=a["success"] if tag in TAGS else slice(None)
                idx=positions(items["normal"]["ids"],a["ids"])
                gi,w,values=order[idx][sel],weights,a[key][sel]
            hit,size=counts(values,gi,w,limits)
            require((size>0).all(),tag)
            stats[tag]=hit/size
        stats["average"]=np.mean([stats[t] for t in TAGS],axis=0)
        stats["six"]=np.mean([stats[t] for t in TAGS[:6]],axis=0)
        for tag,v in stats.items():
            lo,hi=np.quantile(v,[.025,.975])
            yield dict(method=key,tag=tag,lo=lo,hi=hi)


def main(only_clean,audit):
    cal=reference()
    normal=data.clean("normal") if audit else None
    items={t:load(t) for t in (C["ordinary"] if only_clean else ROLES)}
    for tag,a in items.items():
        validate(tag,a,cal,normal)
    c=table("coverage/controls",list(ordinary(items,cal)))
    cols=["tag","method","outcome","n","alerts","rate","scene_rate"]
    print(c.query("group=='all' and method in ['kernel_all_share','b_raw_pred']")[cols].round(4).to_string(index=False))
    if only_clean:
        return
    a=table("coverage/cells",list(attacks(items,cal)))
    s=table("coverage/summary",list(summary(c,a,cal)))
    table("coverage/equal_fpr",list(equal_fpr(items)))
    table("coverage/screen_threshold",list(transfer(items)))
    checks=csv("held/summary").set_index("method").loc[KEYS]
    np.testing.assert_allclose(s[["threshold","threshold1"]],checks[["threshold","threshold1"]],rtol=1e-12)
    table("coverage/intervals",list(intervals(items,cal)))
    print(s[["method","success","auc","tpr","scene_tpr","remaining","six","cw","deepfool",
             "normal","external","gaussian4","speckle"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ordinary",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(R["cpu_threads"]):
        main(args.ordinary,args.audit)
