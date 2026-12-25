"""Summarize the prespecified comparisons with paired, scene-level recalibration."""
import numpy as np
from threadpoolctl import threadpool_limits
from base050 import (Q, P, OUT, CORE, MAIN, TAGS, GROUPS, KEYS, LAYERS, data, require,
                     resnet_score, load, save, sources)
from evaluate048 import threshold_map, avg, cut, roc_auc
from uncertainty048 import resample, draw_thresholds, counts, ci


def subset(a, tag, high=False, common=None):
    valid = np.isin(a["fold"],list(MAIN))
    if tag != "normal":
        valid &= a["success"]
    if common is not None:
        b = common[tag]
        for key in ("scene","ids","label","fold"):
            require(np.array_equal(a[key],b[key]),"shared base identities")
        if tag != "normal":
            valid &= b["success"]
    if high:
        valid &= 1-a["msp"] >= P["high_conf"]
    return valid


def paired(items, name, methods, common=None, confident=True):
    base = items["normal"]
    cuts = {k:threshold_map(base,k,MAIN,P["alpha"]) for k in methods}
    rows, nums, changes = [], [], []
    for high in ([False,True] if confident else [False]):
        scope = "high" if high else "all"
        use = subset(base,"normal",high,common)
        for tag in CORE:
            a = items[tag]
            mask = subset(a,tag,high,common)
            ids = a["ids"][use[a["ids"]]]
            hits = {}
            for k, t in cuts.items():
                v, z = a[k][mask], base[k][ids]
                hit = v > t[a["fold"][mask]]
                hits[k] = hit
                false = z > t[base["fold"][ids]]
                auc = roc_auc(v,z) if len(v) and tag!="normal" else np.nan
                rows.append(dict(scope=scope,tag=tag,method=k,n=len(v),hits=hit.sum(),
                                 tpr=avg(hit),negatives=len(z),fp=false.sum(),fpr=avg(false),
                                 auroc=auc,scan5=avg(v>cut(z,P["alpha"],False))))
            for x,y in Q["comparisons"]:
                if x not in hits or y not in hits:
                    continue
                u,v = hits[x],hits[y]
                changes.append(dict(scope=scope,tag=tag,left=x,right=y,n=len(u),
                                    both=(u&v).sum(),left_only=(u&~v).sum(),
                                    right_only=(~u&v).sum(),neither=(~u&~v).sum()))
    frame = save(name+"_cells",rows)
    save(name+"_changes",changes)
    for (scope,k), sub in frame.groupby(["scope","method"],sort=False):
        f = sub.set_index("tag")
        for group,tags in {**GROUPS,"eight":TAGS}.items():
            a = f.loc[tags]
            ok = a.n>0
            nums.append(dict(scope=scope,method=k,group=group,conditions=ok.sum(),
                             n=a.n.sum(),hits=a.hits.sum(),auroc=a.auroc.mean(),
                             macro=a.tpr.mean(),scan5=a.scan5.mean(),
                             pooled=a.hits.sum()/a.n.sum() if a.n.sum() else np.nan,
                             normal=f.n.normal,fp=f.fp.normal,fpr=f.fpr.normal))
    tbl = save(name+"_groups",nums)
    show = tbl[(tbl.scope=="all") & (tbl.group!="eight")]
    print(name,show.round(5).to_string(index=False),sep="\n",flush=True)
    return tbl


def bootstrap(items, method, weights, mapping, common=None, high=False):
    tags = GROUPS["linf"] if high else TAGS
    b = items["normal"]
    total = np.zeros((len(tags),2,P["bootstrap"]))
    for f,g in MAIN.items():
        s = b["fold"] == g
        rows = np.array([mapping[g][k] for k in b["scene"][s]])
        limits = draw_thresholds(b[method][s], rows, weights[g],P["alpha"])
        for j,t in enumerate(tags):
            a = items[t]
            i = subset(a,t,high,common) & (a["fold"] == f)
            idx = np.array([mapping[f][k] for k in a["scene"][i]],dtype=int)
            total[j] += counts(a[method][i],idx,weights[f],limits)
    valid = np.all(total[:,1] > 0,axis=0)
    rate = np.divide(total[:,0],total[:,1],out=np.full_like(total[:,0],np.nan),where=total[:,1]>0)
    return rate,valid


def intervals(items, name, summary, methods, common=None, confident=True):
    w, m = resample(items["normal"],MAIN)
    rows = []
    for high in ([False,True] if confident else [False]):
        scope = "high" if high else "all"
        samples = {k:bootstrap(items,k,w,m,common,high) for k in methods}
        combos = [(k,None) for k in methods]+[v for v in Q["comparisons"] if set(v)<=set(methods)]
        for x,y in combos:
            a, valid = samples[x]
            if y:
                a = a-samples[y][0]
            groups = {"linf":GROUPS["linf"]} if high else {**GROUPS,"eight":TAGS}
            for group,tags in groups.items():
                s = summary[(summary.scope==scope) & (summary.group==group)].set_index("method")
                if s.loc[x,"conditions"] != len(tags):
                    continue
                point = s.loc[x,"macro"]-(s.loc[y,"macro"] if y else 0)
                z = a[[TAGS.index(tag) for tag in tags]].mean(0)
                use = valid & np.isfinite(z)
                lo,hi = ci(z[use]) if use.any() else (np.nan,np.nan)
                rows.append(dict(group=group,scope=scope,left=x,right=y or "absolute",delta=point,
                                 low=lo,high=hi,draws=use.sum()))
    r = save(name+"_intervals", rows)
    print(name,r[(r.left==Q["primary"][0]) & (r.right==Q["primary"][1])].round(5).to_string(index=False),
          sep="\n",flush=True)


def run():
    vgg = {t:load(t) for t in CORE}
    res = {}
    for tag in CORE:
        b = resnet_score(tag)
        res[tag] = {**b,**{j:b[k] for j,k in Q["resnet"].items()}}
    s = paired(vgg,"primary",KEYS)
    intervals(vgg,"primary",s,LAYERS)
    for a,b,label in [(vgg,res,"common_vgg"),(res,vgg,"common_resnet")]:
        keys = list(Q["resnet"])
        s = paired(a,label,keys,b,False)
        intervals(a,label,s,keys,b,False)
    data.write(OUT/"paired.json",dict(source=sources("paired050.py"),roles=CORE,
               primary=Q["primary"],bootstrap=P["bootstrap"],seed=P["seed"]))


if __name__ == "__main__":
    with threadpool_limits(Q["threads"]):
        run()
