"""Apply separate thresholds and compare with earlier detectors on exactly the same images."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import yaml

from common052 import HERE, OUT, P, K, R, E, TAGS, data, old, table, require, reference
from score052 import read
from evaluate051 import check, thresholds, stats, control_rows, mean, samples, cut
from uncertainty048 import counts, draw_thresholds
from diagnose051 import auc

H = yaml.safe_load((HERE/"review.yaml").read_text("utf-8"))
EXTRA = yaml.safe_load((HERE/"sensitivity.yaml").read_text("utf-8"))["historical"]
FOCUS = H["focus"]+H["compare"]+EXTRA
FOLDS = {"screen":old.P["screen_fold"],"held":old.P["held_fold"]}
require(E["fpr"]==old.E["fpr"] and E["high_confidence"]==old.E["high_conf"],"metric definitions")


def region(a):
    for kind in ("gain","kernel"):
        prefix = kind+"_all_"
        a[prefix+"random_share"] = a[prefix+"random"]/np.maximum(K["floor"],a[prefix+"total"])
    return a


def scores(split,t="normal"):
    a = region(read(split,t))
    prior = reference(split,t)
    for col in ("ids","label","scene","fold","success"):
        np.testing.assert_array_equal(a[col], prior[col])
    a.update({m:prior[m] for m in EXTRA})
    return a


def inputs(split):
    roles = H["ordinary"]+list(TAGS)
    if split=="screen":
        roles += ["brightness"]
    items = {t:scores(split,t) for t in roles}
    items["calibration"] = scores("calibration")
    check(items,FOLDS[split])
    require(len(items["calibration"]["ids"])==P["screens"]["calibration"],"calibration count")
    for t in roles:
        a = items[t]
        require(np.all(a["fold"]==FOLDS[split]), t)
        require(not set(a["scene"])&set(items["calibration"]["scene"]),t+" overlap")
        if t!="external":
            for k in ("ids","label","scene"):
                require(np.array_equal(a[k],items["normal"][k]), (t,k))
        else:
            require(len(set(a["scene"]))==len(a["scene"]), "duplicate scene")
            seen = {row["target_serial"] for rows in data.records().values() for row in rows}
            require(not set(a["serial"])&seen, "serial overlap")
        require(all(np.isfinite(a[m]).all() for m in FOCUS), t)
    return items


def methods(base):
    return list(dict.fromkeys(FOCUS+E["candidates"]+[k for k in base
        if k.startswith(("gain_","kernel_","head_")) and
        not k.endswith("bottom50") and k not in ("head_clc","head_loss")]))


def report(items, split, keys):
    n,cal = items["normal"],items["calibration"]
    rows, totals = [], []
    for key in keys:
        limits = thresholds(cal,key)
        sub = [stats(items[t],n,t,key,limits) for t in TAGS]
        rows.extend(sub)
        metrics = {k:mean([r[k] for r in sub]) for k in ("auc","tpr","tpr1","scan5","scan1")}
        v = {t:mean(items[t][key]>limits[0]) for t in H["ordinary"]}
        totals.append(dict(method=key, **metrics, **v, fpr1=mean(n[key]>limits[1]),
                           threshold=limits[0],threshold1=limits[1], n=len(n[key]),
                           alarms=int(sum(x["alarms"] for x in sub)),success=sum(x["success"] for x in sub),
                           false_alarms=(n[key]>limits[0]).sum(), high_n=sum(x["high_n"] for x in sub[:6]),
                           high_hits=sum(x["high_hit"] for x in sub[:6]),
                           six=mean([r["tpr"] for r in sub[:6]]), cw=sub[-2]["tpr"],df=sub[-1]["tpr"],
                           b4=mean([r["tpr"] for r in sub[:3]]),b8=mean([r["tpr"] for r in sub[3:6]])))
    table(split+"/cells",rows)
    table(split+"/controls",list(control_rows(items,keys)))
    frame = table(split+"/summary",totals).set_index("method")
    keep = ["auc","tpr","scan5","normal","external","gaussian4","speckle","b4","b8","cw","df"]
    print(split,"successful",sub and sum(x["success"] for x in sub),flush=True)
    print(frame.loc[FOCUS,keep].mul(100).round(2).to_string(),flush=True)
    return frame


def class_rows(items,keys):
    for tag in ("normal","external"):
        a = items[tag]
        y = a["label"]
        for key in keys:
            alarm = a[key] > thresholds(items["calibration"],key)[0]
            wrong = a["pred"]!=y
            for i in np.unique(y):
                label = data.manifest()["class_names"][i]
                serials = np.unique(a["serial"][y==i]).tolist() if tag=="external" else []
                for serial in ["all",*serials]:
                    sel = y==i
                    if serial!="all":
                        sel &= a["serial"]==serial
                    yield dict(tag=tag,method=key,label=label,serial=serial,n=sel.sum(),
                               fp=(sel&alarm).sum(), wrong=(sel&wrong).sum(),
                               wrong_alarm=(sel&alarm&wrong).sum(), correct=(sel&~wrong).sum(),
                               correct_alarm=(sel&alarm&~wrong).sum())


def matched(items, keys):
    """Per-positive win rate across same-prediction controls with similar confidence/distance."""
    for t in TAGS:
        a = items[t]
        use = a["success"]
        for group in ("normal","calibration","external"):
            ref=items[group]
            similar = (a["pred"][use,None]==ref["pred"][None,:]) & (
                a["scene"][use,None]!=ref["scene"][None,:])
            dg = abs(a["gap"][use,None]-ref["gap"][None,:])
            da = np.sqrt(a["b_raw_pred"][use,None])
            db = np.sqrt(ref["b_raw_pred"][None,:])
            dd = np.maximum(da/db, db/da)
            gap = dg<=E["match_gap"]
            md = dd<=1+E["match_distance_fraction"]
            for mode,mask in (("gap",gap),("md",md),("both",gap&md)):
                i,j=np.where(similar&mask)
                for key in keys:
                    p=a[key][use][i]
                    n=ref[key][j]
                    wins=(p>n)+.5*(p==n)
                    sizes=np.bincount(i)
                    take=sizes>0
                    weight=mean(np.bincount(i,weights=wins)[take]/sizes[take]) if len(i) else np.nan
                    yield dict(tag=t, method=key, reference=group, match=mode, success=use.sum(),
                               positive=take.sum(),controls=len(np.unique(j)),pairs=len(i),win=weight,
                               gap_difference=mean(dg[i,j]),distance_ratio=mean(dd[i,j]))


def guarded_split(items,split,keys):
    simple = H["ordinary"]
    if split=="held":
        paths = pd.read_csv(OUT/"screen"/"four_groups.csv",encoding="utf-8",float_precision="round_trip")
        source = paths[paths.mode_name=="descriptive"].set_index("method")
    for key in keys:
        alpha = E["fpr"][0]
        bounds = {t:cut(items[t][key],alpha,False) for t in simple}
        choices = {"descriptive":(max(bounds.values()),max(bounds,key=bounds.get))}
        if split=="held":
            choices["screen_cutoff"]=(source.loc[key,"threshold"],source.loc[key,"limiting_group"])
        for how,(threshold,limiting) in choices.items():
            sizes = {t:len(items[t][key]) for t in simple}
            hits = {t:int(np.sum(items[t][key]>threshold)) for t in simple}
            freq = {t:hits[t]/sizes[t] for t in simple}
            tpr = {t:mean(items[t][key][items[t]["success"]]>threshold) for t in TAGS}
            if how=="descriptive":
                require(max(freq.values())<=alpha, key)
            yield dict(method=key,mode_name=how,limiting_group=limiting,threshold=threshold,
                       worst=max(freq.values()),mean_tpr=mean(list(tpr.values())),
                       six=mean([tpr[t] for t in TAGS[:6]]), **tpr,
                       **{"fp_"+t:hits[t] for t in simple},**{"fpr_"+t:freq[t] for t in simple})


def intervals(items, keys):
    require(E["bootstrap"] == old.E["bootstrap"], "bootstrap draws")
    rng=np.random.default_rng(E["seed"])
    n,c = items["normal"],items["calibration"]
    gi,w=samples(n,rng)
    ci,u=samples(c,rng)
    results={}
    for key in keys:
        limit=draw_thresholds(c[key],ci,u,E["fpr"][0])
        dist={}
        for t in ["normal",*TAGS]:
            a = items[t]
            use = slice(None) if t=="normal" else a["success"]
            hit, size=counts(a[key][use],gi[use],w,limit)
            require(np.all(size>0),t)
            dist[t]=hit/size
        dist["average"]=np.mean([dist[t] for t in TAGS],axis=0)
        dist["six"]=np.mean([dist[t] for t in TAGS[:6]],axis=0)
        results[key]=dist
    for key,dist in results.items():
        for ref in ["absolute",*H["refs"]]:
            if ref==key:
                continue
            for tag,x in dist.items():
                delta = x if ref=="absolute" else x-results[ref][tag]
                low,high=np.quantile(delta,[.025,.975])
                yield dict(method=key,reference=ref,tag=tag,lo=low,hi=high)


def mechanism(items):
    for t,a in items.items():
        sel = a["success"] if t in TAGS else slice(None)
        for key in H["focus"]:
            x=a[key][sel]
            out = {ref:float(spearmanr(x,a[ref][sel]).statistic) for ref in
                   ("b_raw_pred","a_pos_pred","head_flat","gap","kernel_random","kernel_total","vote")}
            yield dict(tag=t,method=key,n=len(x),q25=np.quantile(x,.25),median=np.median(x),
                       q75=np.quantile(x,.75),**out)


def quant(items,keys):
    for t in H["quantized"]:
        a=items[t]
        q=scores("screen","q8_"+t)
        for k in ("ids","success","label","scene"):
            require(np.array_equal(q[k],a[k]),(t,k))
        n = items["normal"]
        common = a["success"]&(n["pred"]==n["label"])&(a["pred"]!=a["label"])&(q["pred"]!=q["label"])
        for key in keys:
            limit=thresholds(items["calibration"],key)[0]
            yield dict(tag=t,method=key,success=a["success"].sum(),common=common.sum(),
                       before=(a[key][common]>limit).sum(),after=(q[key][common]>limit).sum(),
                       fixed_before=(a[key][a["success"]]>limit).sum(),
                       fixed_after=(q[key][a["success"]]>limit).sum(),
                       auc=auc(q[key][common],items["normal"][key]))


def main(split,include_quant):
    items=inputs(split)
    keys=methods(items["normal"])
    report(items,split,keys)
    for name,rows in (("by_class",class_rows(items,FOCUS)),("matched",matched(items,H["focus"])),
                      ("four_groups",guarded_split(items,split,FOCUS)),("intervals",intervals(items,FOCUS)),
                      ("mechanism",mechanism(items))):
        table(split+"/"+name,list(rows))
    if include_quant and split=="screen":
        table("screen/quantized",list(quant(items,FOCUS)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("panels",choices=list(FOLDS),nargs="+")
    parser.add_argument("--quant",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(R["cpu_threads"]):
        for panel in args.panels:
            main(panel,args.quant)
