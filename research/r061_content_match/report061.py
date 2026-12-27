"""Fixed-threshold detection, descriptive equal-FPR comparisons and paired scene uncertainty."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from base061 import check, read, write, digest, source, cut
from evaluate061 import (METHODS, CANDIDATES, TEST, EVIDENCE, archive_scores, sources, SIMPLE)
from split061 import WORK
from model061 import E, S, T
from pairs061 import win

REPORT = WORK/"report"
NEG = [*S["controls"],*S["matched"]]
KEY = "conditional_rank"
CONTROL = ["conditional_bce","plain_rank","plain_bce"]
NETS = [*CONTROL, KEY]


def load():
    d = source()
    meta = read(EVIDENCE)
    check(meta["weights"]==archive_scores() and meta["sources"]==sources() and
          meta["fit"]==digest(WORK/"fit_inputs.json"),"score binding")
    records = {}
    for tag,row in meta["details"].items():
        p = TEST/(tag+".npz")
        check(digest(p)==row["file"],p)
        records[tag] = d.read_pack(p,dict(tag=tag,pixels=row["pixels"],sources=meta["sources"],
                                             weights=meta["weights"],fit=meta["fit"]))
    pairs = {}
    for name,val in meta["pairs"].items():
        p = WORK/"correspondence"/(name+".npz")
        check(digest(p)==val,p)
        pairs[name] = d.read_pack(p,dict(source=meta["sources"]))
    return records,pairs


def table(name,rows):
    REPORT.mkdir(exist_ok=True,parents=True)
    f = pd.DataFrame(rows)
    f.to_csv(REPORT/(name+".csv"),index=False,encoding="utf-8")
    return f


def threshold(x,mode):
    if mode=="calibrated":
        return cut(x,E["alpha"])
    if mode=="equal_fpr":
        return float(np.sort(x)[-1-int(len(x)*E["alpha"])])
    raise ValueError(mode)


def auc(v,n):
    return float((rankdata(np.r_[v,n])[:len(v)].mean()-(len(v)+1)/2)/len(n)) if len(v) else np.nan


def split_name(method):
    if method in SIMPLE:
        return dict(method=method,seed=0)
    variant,seed=method.rsplit("_",1)
    return dict(method=variant,seed=int(seed))


def comparisons(records, pairs):
    norm = records["normal"]
    for full in METHODS:
        s = norm[full]
        for rule,role in zip(E["rules"],["cal","normal"], strict=True):
            th = threshold(records[role][full],rule)
            src = dict(**split_name(full),rule=rule,threshold=th)
            for tag,a in records.items():
                scores = a[full]
                used = a["used"]
                yield cell(src,tag,th,scores[used],s)
                if tag in ("normal","external"):
                    yield cell(src,tag+"_wrong",th,scores[a["pred"]!=a["label"]],s)
                    yield cell(src,tag+"_correct",th,scores[a["pred"]==a["label"]],s)
                if tag in CANDIDATES:
                    yield cell(src,tag+"_all",th,scores,s)
                    if full not in SIMPLE:
                        stable = a["qkeep"]
                        yield cell(src,tag+"_stable",th,scores[stable],s)
                        yield cell(src,tag+"_q8",th,a["q8_"+full][stable],s)
            if full in SIMPLE:
                continue
            for name,q in pairs.items():
                yield cell(src,name+"_native",th,q[full][:,:2].ravel(),s)
                yield cell(src,name+"_swapped",th,q[full][:,2:].ravel(),s)


def cell(src,tag,th,v,s):
    return dict(**src,tag=tag,k=int((v>th).sum()),n=len(v),
                rate=(v>th).mean() if len(v) else np.nan,auc=auc(v,s))


def by_pairs(pairs):
    for name,q in pairs.items():
        for key in METHODS:
            if key in SIMPLE:
                continue
            vals = win(q[key])
            yield dict(tag=name,**split_name(key),n=len(vals),wins=int((vals==1).sum()),
                       ties=int((vals==.5).sum()),rate=vals.mean())


def gate(detail, outcomes):
    g = E["gates"]
    pairs = outcomes[outcomes.tag==S["fit"]+"_interior"].set_index(["method","seed"])
    for rule in E["rules"]:
        for seed in T["seeds"]:
            frame = detail[(detail.seed==seed)&(detail.rule==rule)].pivot(
                index="method",columns="tag",values="rate")
            for name,baselines in [(KEY,CONTROL[:2]),("plain_rank",["plain_bce"]),
                                   ("conditional_bce",["plain_bce"])]:
                q = frame.loc[name]
                higher = (q.loc[E["fixed_primary"]]-frame.loc[baselines,E["fixed_primary"]]).min()
                extra = frame.loc[baselines,NEG].rsub(q[NEG],axis=1).max().max()
                pair_rate = pairs.loc[(name,seed),"rate"]
                good = (higher>=g["primary_increment"] and q[S["fit"]]>=g["direct_min"]
                        and q[NEG].max()<=g["max_control"] and extra<=g["max_extra_control"]
                        and pair_rate>=g["min_pair_win"])
                yield dict(method=name,seed=seed,rule=rule,increment=higher,direct=q[S["fit"]],
                           transfer=q["transfer"],worst=q[NEG].max(),worst_name=q[NEG].idxmax(),
                           extra=extra,pair_rate=pair_rate,passed=bool(good))


def overlap(records):
    for rule,role in zip(E["rules"],["cal","normal"],strict=True):
        for seed in T["seeds"]:
            names = {k:f"{k}_{seed}" for k in NETS}
            for alt in [*CONTROL,"share","gap"]:
                first,second=names[KEY],names.get(alt,alt)
                c1=threshold(records[role][first],rule)
                c2=threshold(records[role][second],rule)
                for tag in ("normal",*CANDIDATES,*NEG):
                    r = records[tag]
                    sel = r["used"]
                    u,v = r[first][sel]>c1,r[second][sel]>c2
                    yield dict(seed=seed,rule=rule,tag=tag,baseline=alt,n=len(u),
                               both=(u&v).sum(),new=(u&~v).sum(),lost=(v&~u).sum(),none=(~u&~v).sum())


def summarize(f):
    return f.groupby(["method","rule","tag"],as_index=False).agg(
        n=("n","first"),hits=("k","mean"),minimum=("k","min"),maximum=("k","max"),
        mean_rate=("rate","mean"),mean_auc=("auc","mean"))


def main():
    records, pairs = load()
    detail=table("rates",comparisons(records,pairs))
    win_stats=table("pair_win",by_pairs(pairs))
    gates=table("gates",gate(detail,win_stats))
    aggregate=table("summary",summarize(detail))
    table("overlap",overlap(records))
    print("Paired gate",gates[gates.method==KEY].to_string(index=False),flush=True)
    for rule in E["rules"]:
        rows=aggregate[aggregate.rule==rule].pivot(index="method",columns="tag",values="mean_rate")
        print(rule,rows[["normal","normal_wrong",*CANDIDATES,*NEG]].round(3).to_string())
    print(win_stats.groupby(["method","tag"]).rate.mean().unstack().round(3).to_string())
    n=gates[gates.rule=="equal_fpr"].groupby("method").passed.sum()
    generated=("rates","summary","pair_win","gates","overlap")
    write(REPORT/"decision.json",dict(inputs=digest(EVIDENCE),source=digest(Path(__file__)),
          files={k+".csv":digest(REPORT/(k+".csv")) for k in generated},passed={k:int(v) for k,v in n.items()},
          continue_recommended=bool(n[KEY]>=E["gates"]["min_seeds"])))


if __name__=="__main__":
    main()
