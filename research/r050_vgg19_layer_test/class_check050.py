"""Post-hoc calibration diagnostic using predicted class only; no new feature extraction."""
import numpy as np
from base050 import (P,Q,CORE,TAGS,MAIN,LAYERS,OUT,load,data,save,resnet_score,require)
from evaluate048 import cut, avg, threshold_map


def thresholds(base,key):
    k = len(data.manifest()["class_names"])
    limits = np.full((max(MAIN)+1,k),np.nan)
    rows = []
    for f,g in MAIN.items():
        for j,label in enumerate(data.manifest()["class_names"]):
            z = base[key][(base["fold"]==g) & (base["pred"]==j)]
            threshold = cut(z,P["alpha"])
            limits[f,j] = threshold
            rows.append(dict(method=key,fold=f,calibration=g,pred=label,n=len(z),threshold=threshold))
    return limits,rows


def alarm(a,key,limits):
    use = np.isin(a["fold"],list(MAIN))
    conf = limits[a["fold"],a["pred"]]
    require(np.isfinite(conf[use]).all(), "missing calibrated group")
    return use & (a[key]>conf)


def check(items, methods, arch):
    base = items["normal"]
    neg = np.isin(base["fold"],list(MAIN))
    wrong = neg & (base["pred"]!=base["label"])
    rows,summary,limits = [],[],[]
    for key in methods:
        t,rows_t = thresholds(base,key)
        limits.extend(dict(arch=arch,**r) for r in rows_t)
        global_t = threshold_map(base,key,MAIN,P["alpha"])
        fp = alarm(base,key,t)
        baseline = base[key]>global_t[base["fold"]]
        stats,old = [],[]
        for tag in TAGS:
            a = items[tag]
            m = np.isin(a["fold"],list(MAIN)) & a["success"]
            new = alarm(a,key,t)[m]
            ref = a[key][m] > global_t[a["fold"][m]]
            stats.append(new.mean())
            old.append(ref.mean())
            rows.append(dict(arch=arch,method=key,tag=tag,n=len(ref),hits=new.sum(),before=ref.sum(),
                             gained=np.sum(new & ~ref),lost=np.sum(~new & ref),tpr=new.mean(),
                             tpr_before=ref.mean()))
        summary.append(dict(arch=arch,method=key,baseline=avg(old),tpr=avg(stats),
                            tpr4=avg(stats[:3]),tpr8=avg(stats[3:6]),tpr6=avg(stats[:6]),
                            cw=stats[-2],df=stats[-1],baseline_fpr=avg(baseline[neg]),
                            fpr=avg(fp[neg]),wrong=avg(fp[wrong]),false=fp.sum(),n=neg.sum()))
    return rows,summary,limits


if __name__=="__main__":
    a = check({k:load(k) for k in CORE},LAYERS,"vgg19")
    b = check({k:resnet_score(k) for k in CORE},list(Q["resnet"].values()),"resnet18")
    for name,u,v in zip(["class_cells","class_summary","class_limits"],a,b,strict=True):
        out = save(name,u+v)
        if name == "class_summary":
            print(out.round(5).to_string(index=False))
