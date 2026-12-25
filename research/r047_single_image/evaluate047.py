"""Out-of-scene calibration, condition-balanced reporting, paired bootstrap and controls."""
import numpy as np
from scipy.stats import rankdata

from experiment import (P, TAGS, data, require, to_csv, cluster_weights, cluster_means, interval)
from methods import METHODS, PERMS
from capture047 import scores, ORDINARY, C

POST = ["reverse", "absolute", "free_reverse", "free_absolute"]
ALL = METHODS + POST


def get(tag):
    a = scores(tag)
    for name, key in (("", "derivative"), ("free_", "free")):
        a[name+"reverse"] = -a[key]
        # Zero is the mean over the 17° fit set.
        a[name+"absolute"] = abs(a[key])
    return a


def mean(arr):
    return float(np.mean(arr)) if len(arr) else np.nan


def cut(z, calibration=True):
    n = len(z)
    k = int(np.ceil((1-P["alpha"])*(n+1))) if calibration else n-int(np.floor(P["alpha"]*n))
    require(0 < k <= n and np.isfinite(z).all(), "calibration")
    return np.partition(z, k-1, axis=0)[k-1]


def limits(z, folds):
    return np.stack([cut(z[folds == (f+1)%3]) for f in range(3)])


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return np.nan
    n = len(pos)
    r = rankdata(np.r_[pos,neg])[:n]
    return (r.sum()-n*(n+1)/2)/(n*len(neg))


def matched(a, base):
    # Scores do not participate in selection. Controls may be reused.
    c = np.flatnonzero(base["pred"]!=base["label"])
    i = np.flatnonzero(a["success"])
    if not len(c):
        return i[:0], i[:0]
    x = -a["margin"][i,None]
    y = -base["margin"][None,c]
    ratio = np.maximum(x,y)/np.maximum(1e-12,np.minimum(x,y))
    prob = np.abs(a["msp"][i,None]-base["msp"][None,c])
    ok = ((a["fold"][i,None]==base["fold"][None,c]) &
          (a["scene"][i,None]!=base["scene"][None,c]) &
          (a["pred"][i,None]==base["pred"][None,c]) &
          (ratio<=C["match_margin_ratio"]) & (prob<=C["match_confidence_gap"]))
    valid = ok.any(1)
    j = np.where(ok, ratio + prob, np.inf).argmin(1)
    return i[valid], c[j[valid]]


def controls(base, extra, cuts, alt):
    rows, groups, stress = [], [], []
    for role, arr in (("normal",base),("external",extra)):
        correct = arr["label"]==arr["pred"]
        masks = {role:np.ones(len(correct), bool), role+"_wrong":~correct, role+"_ok":correct}
        if role == "normal":
            masks["same_types"] = np.isin(arr["label"],np.unique(extra["label"]))
        for k in ALL:
            flag = arr[k] > cuts[k][arr["fold"]]
            for kind,m in masks.items():
                rows.append(dict(method=k, role=kind, n=m.sum(), alarms=flag[m].sum(),
                                 fpr=mean(flag[m]), fpr17=mean(arr[k][m]>alt[k])))
            ids = arr["serial"] if role=="external" else np.array(data.manifest()["class_names"])[arr["label"]]
            for label in np.unique(ids):
                m = ids==label
                groups.append(dict(method=k,role=role,group=label,n=m.sum(),alarms=flag[m].sum(),
                                   fpr=mean(flag[m]),correct=mean(correct[m])))
    for tag in ORDINARY:
        a = get(tag)
        same = a["pred"]==base["pred"]
        for k in ALL:
            flag = a[k]>cuts[k][a["fold"]]
            stress.append(dict(method=k, tag=tag, n=len(same), alarms=flag.sum(), fpr=flag.mean(),
                               stable=same.sum(), fpr_stable=mean(flag[same]), fpr_changed=mean(flag[~same])))
    to_csv("groups",groups)
    to_csv("ordinary",stress)
    return to_csv("normal", rows)


def permutation_test(base, a, tag):
    z, v = base["permutations"], a["permutations"]
    thresh = limits(z,base["fold"])
    hit = v>thresh[a["fold"]]
    fpr = (z>thresh[base["fold"]]).mean(0)
    require(np.array_equal(v[:,0],a["period"]), "identity")
    for j,perm in enumerate(PERMS):
        yield dict(tag=tag, permutation="".join(map(str,perm)), original=j==0, fpr=fpr[j],
                   tpr=hit[a["success"],j].mean(), auroc=auc(v[a["success"],j],z[a["ids"],j]))


def run():
    base, extra, held = get("normal"), get("external"), get("cal17")
    for f in range(3):
        cal = set(base["scene"][base["fold"]==(f+1)%3])
        for t in (base, extra):
            require(not cal & set(t["scene"][t["fold"]==f]), "calibration leakage")
    cuts = {k:limits(base[k],base["fold"]) for k in ALL}
    alt = {k:cut(held[k]) for k in ALL}
    to_csv("thresholds",[dict(method=k,fold=f,threshold=cuts[k][f],threshold17=alt[k],
                              n=(base["fold"]==(f+1)%3).sum()) for k in ALL for f in range(3)])
    negatives = controls(base,extra,cuts,alt)
    rows, qrows, pairs, perms = [], [], [], []
    weights, scene = cluster_weights(base["scene"])
    boot = {k:[] for k in ALL}
    for tag in TAGS:
        a, b = get(tag), get("q8_"+tag)
        ids, ok = a["ids"], a["success"]
        clean_correct = base["pred"][ids] == a["label"]
        new = clean_correct & (b["pred"] != a["label"])
        both = ok & new
        high = ok & (1-a["msp"]>=C["high_confidence"])
        require((~ok | (clean_correct & (a["pred"]!=a["label"]))).all(), "success")
        require(np.array_equal(ids,b["ids"]) and np.array_equal(a["fold"],base["fold"][ids]), "ids")
        i,j = matched(a,base)
        perms.extend(permutation_test(base,a,tag))
        for k in ALL:
            z, v, q = base[k][ids], a[k], b[k]
            roc = cut(z,False)
            thresholds = cuts[k][a["fold"]]
            flag, flagq = v>thresholds, q>thresholds
            ref = base[k]>cuts[k][base["fold"]]
            boot[k].append(cluster_means(flag[ok],scene[ids[ok]],weights))
            rec = dict(method=k,tag=tag)
            rows.append(dict(**rec,n=len(v),successful=ok.sum(), alarms=flag[ok].sum(),tpr=mean(flag[ok]),
                             auroc=auc(v[ok],z),fpr=mean(ref[ids]),tpr_all=flag.mean(),auroc_all=auc(v,z),
                             tpr17=mean(v[ok]>alt[k]),tpr5=mean(v[ok]>roc),fpr5=mean(z>roc),
                             n_high=high.sum(),tpr_high=mean(flag[high]), alarms_high=flag[high].sum(),
                             high_auc=auc(v[high],z), positive_change=mean(v[ok]>z[ok]),
                             mean_change_sd=mean(v[ok]-z[ok])/z.std(ddof=1)))
            qrows.append(dict(**rec,original=ok.sum(),survived=both.sum(),after=new.sum(),
                              tpr_fixed=mean(flagq[ok]),auc_fixed=auc(q[ok],z), tpr_new=mean(flagq[new]),
                              tpr_before=mean(flag[both]),tpr_after=mean(flagq[both]),auroc_after=auc(q[both],z),
                              identical_pred=mean(b["pred"][ok]==a["pred"][ok])))
            win = (v[i]>base[k][j]).astype(float) + .5*(v[i]==base[k][j])
            pairs.append(dict(**rec,n=len(i),unique=len(np.unique(j)),denominator=ok.sum(),above=mean(win),
                              equal_control=mean([mean(win[j==l]) for l in np.unique(j)]),
                              tpr=mean(flag[i]),fpr_wrong=mean(ref[j])))
    df = to_csv("metrics",rows)
    quant = to_csv("quantized",qrows)
    to_csv("matches",pairs)
    to_csv("permutations",perms)
    summaries = []
    avg = {k:np.mean(boot[k],0) for k in ALL}
    for k in ALL:
        s = df[df.method==k].set_index("tag").loc[TAGS]
        neg = negatives[negatives.method==k].set_index("role")
        q = quant[quant.method==k]
        lo,hi = interval(avg[k])
        summaries.append(dict(method=k,posthoc=k in POST,auroc=s.auroc.mean(),tpr=s.tpr.mean(),low=lo,high=hi,
                              tpr4=s.tpr.iloc[:3].mean(),tpr8=s.tpr.iloc[3:6].mean(),cw=s.tpr.cw,df=s.tpr.deepfool,
                              tpr5=s.tpr5.mean(),tpr_all=s.tpr_all.mean(),tpr17=s.tpr17.mean(),
                              fpr17=neg.fpr17.normal,normal=neg.fpr.normal,wrong=neg.fpr.normal_wrong,
                              external=neg.fpr.external, q8_fixed=q.tpr_fixed.mean(),
                              q8_before=q.tpr_before.mean(),q8_after=q.tpr_after.mean()))
    table = to_csv("summary",summaries).set_index("method")
    diff = []
    for k in ("derivative","period","period4","reverse","absolute","maha"):
        for ref in ALL:
            if ref==k:
                continue
            low,high = interval(avg[k]-avg[ref])
            diff.append(dict(method=k,ref=ref,delta=table.tpr[k]-table.tpr[ref],low=low,high=high))
    to_csv("intervals",diff)
    print(table[["auroc","tpr","tpr4","tpr8","cw","df","normal","wrong","external","q8_fixed"]].round(5).to_string())


if __name__=="__main__":
    run()
