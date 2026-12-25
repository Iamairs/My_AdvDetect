"""Audit the class-distance finding using only r048 scores. No additional detector."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from base049 import (Q, P, SETTINGS, TAGS, OUT, require, config, sources, save, load_result,
                     threshold_map, data)
from base048 import OUT as PREV
from uncertainty048 import resample, counts, draw_thresholds, ci
from evaluate048 import avg, roc_auc

E = config("evidence.yaml")
PROTOCOL = SETTINGS["protocols"]["confirm"]
GROUPS = E["conditions"]
require([*GROUPS["linf"], *GROUPS["l2"]] == TAGS, "conditions")


def selected(a, tag, subset):
    mask = np.isin(a["fold"],list(PROTOCOL))
    if tag in TAGS:
        mask &= a["success"]
    if subset == "confident":
        mask &= 1-a["msp"] >= P["high_conf"]
    return mask


def tabulate(items):
    rows, changes = [], []
    clean = items["normal"]
    cuts = {k:threshold_map(clean,k,PROTOCOL,P["alpha"]) for k in E["compare"]}
    ref = pd.read_csv(PREV/"confirm_cells.csv", encoding="utf-8").set_index(["method","tag"])
    normal = pd.read_csv(PREV/"confirm_controls.csv", encoding="utf-8").set_index(["method","role"])
    for subset in ["all","confident"]:
        for tag in ["normal",*TAGS]:
            a = items[tag]
            ok = selected(a,tag,subset)
            ids = a["ids"][ok]
            base = selected(clean,"normal",subset)
            w = a["ids"][base[a["ids"]]]
            alarms = {}
            for k, t in cuts.items():
                z = a[k][ok]
                alarms[k] = z > t[a["fold"][ok]]
                if tag in TAGS:
                    prev = ref.loc[k,tag]
                    expected = prev.hits_high if subset == "confident" else prev.alarms
                    n = prev.n_high if subset == "confident" else prev.success
                    require(n == len(z) and alarms[k].sum() == expected, (k, tag, subset))
                    q = items["q8_"+tag][k][ok] > t[a["fold"][ok]]
                else:
                    if subset == "all":
                        require(alarms[k].sum() == normal.loc[k,"normal"].alarms, k)
                    q = alarms[k]
                rows.append(dict(subset=subset, tag=tag, method=k, n=len(z), hits=alarms[k].sum(),
                                 rate=avg(alarms[k]), q8=q.sum(), rate_q8=avg(q), controls=len(w),
                                 auc=roc_auc(z,clean[k][w]) if len(z) and tag in TAGS else np.nan))
            a1,b1 = alarms[E["primary"]],alarms[E["final"]]
            changes.append(dict(subset=subset,tag=tag,n=len(ids),both=(a1 & b1).sum(),
                                early_only=(a1 & ~b1).sum(),final_only=(~a1 & b1).sum(),
                                neither=(~a1 & ~b1).sum()))
    cells = save("evidence_cells",rows)
    save("evidence_changes",changes)
    by_group = []
    for subset in ("all","confident"):
        valid = cells[cells.subset == subset]
        for group,tags in GROUPS.items():
            for k in E["compare"]:
                a = valid[(valid.method == k) & valid.tag.isin(tags)]
                c = valid[(valid.method == k) & (valid.tag == "normal")].iloc[0]
                by_group.append(dict(subset=subset, group=group, method=k, conditions=(a.n>0).sum(),
                                     n=a.n.sum(), hits=a.hits.sum(), pooled=a.hits.sum()/a.n.sum(),
                                     macro=a.rate.mean(), auc=a.auc.mean(), q8=a.rate_q8.mean(),
                                     fp=c.hits, negatives=c.n, fpr=c.rate))
    y = save("evidence_groups",by_group)
    print(y.round(5).to_string(index=False))
    return y


def sample(items, groups, weights, lookup, key, subset):
    clean = items["normal"]
    n = len(groups)
    acc = np.zeros((n,2,P["bootstrap"]))
    for f,g in PROTOCOL.items():
        cal = clean["fold"] == g
        i = np.array([lookup[g][s] for s in clean["scene"][cal]])
        cut = draw_thresholds(clean[key][cal],i,weights[g],P["alpha"])
        for j,tag in enumerate(groups):
            a = items[tag]
            mask = selected(a,tag,subset) & (a["fold"] == f)
            idx = np.asarray([lookup[f][s] for s in a["scene"][mask]],dtype=int)
            acc[j] += counts(a[key][mask],idx,weights[f],cut)
    require(np.all(acc[:,1] > 0), "empty condition")
    return np.mean(acc[:,0]/acc[:,1],axis=0)


def run():
    items = {t:load_result(t) for t in ["normal",*TAGS,*("q8_"+t for t in TAGS)]}
    y = tabulate(items)
    weights, lookup = resample(items["normal"],PROTOCOL)
    rows = []
    for subset,group in [("all","linf"),("confident","linf"),("all","l2")]:
        delta = sample(items,GROUPS[group],weights,lookup,E["primary"],subset)-sample(
            items,GROUPS[group],weights,lookup,E["final"],subset)
        lo,hi = ci(delta)
        sub = y[(y.subset==subset) & (y.group==group)].set_index("method")
        rows.append(dict(subset=subset,group=group,metric="macro_detection_difference",
                         difference=sub.loc[E["primary"],"macro"]-sub.loc[E["final"],"macro"],lo=lo,hi=hi))
    print(save("evidence_intervals",rows).round(5).to_string(index=False))
    data.write(OUT/"evidence.json",dict(source=sources("evidence049.py","evidence.yaml",
                                                      "matched049.py","matched.yaml"),
                                       upstream=data.digest(PREV/"confirmation.json"),
                                       inputs={t:data.digest(PREV/"confirm"/(t+".npz")) for t in items}))


if __name__ == "__main__":
    with threadpool_limits(Q["threads"]):
        run()
