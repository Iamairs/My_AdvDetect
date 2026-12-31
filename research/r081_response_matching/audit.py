"""独立复算逐图判决、秩和 AUROC，按父场景配对重抽。"""
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from features import P,OUT,HERE,TARGET,check,read,digest,write,CFG,ROOT,stamp
from fit import names, LOCK
from evaluate import scores, families, NORMALS
import intervals074 as boot


def table(key):
    return pd.read_csv(OUT/(key+".csv"),encoding="utf-8")


def audit(g):
    base = g["normal"]
    df = table("detail_runs").set_index(["rule","method","tag"])
    controls = table("controls_runs").query("subset=='all'").set_index(["rule","method","group"])
    n = len(base["ids"])
    assert n==1629 and len(set(base["scene"]))==313
    for k in names():
        ref = base[k].astype(float)
        for tag,row in g.items():
            vals = row[k].astype(float)
            count = len(vals)
            if tag not in NORMALS:
                ranks = rankdata(np.r_[vals,ref])[:count]
                auc = (ranks.sum()-count*(count+1)/2)/(count*n)
            for rule in ["same_fp","fixed"]:
                hit = 0
                for f in P["folds"]:
                    if rule=="same_fp":
                        r = ref
                        rank = len(r)-int(n*P["alpha"])
                    else:
                        r = ref[base["fold"]!=f]
                        rank = ceil((len(r)+1)*(1-P["alpha"]))
                    limit = np.partition(r,rank-1)[rank-1]
                    hit += np.count_nonzero(vals[row["fold"]==f]>limit)
                if tag in NORMALS:
                    line = controls.loc[(rule,k,tag)]
                    assert line.n==count and line.alarm==hit
                else:
                    line = df.loc[(rule,k,tag)]
                    assert line.n==count and line.hit==hit and abs(line.auc-auc)<1e-10
    # 核对原始归档三个来源、逐条件的分母、检出和 AUROC。
    old = pd.read_csv(ROOT/CFG["output"]/"results/detail.csv",encoding="utf-8")
    old = old[(old.target==TARGET)&(old.scope=="confirm")&old.method.isin(P["baselines"])&old.rule.isin(["fixed","same_fp"])]
    old = old.set_index(["rule","method","tag"])
    assert len(old)==200
    for k in ["auc","n","hit","tpr"]:
        np.testing.assert_allclose(old[k],df.loc[old.index,k],atol=1.e-10,rtol=0)
    return dict(auc=len(df)//2,counts=len(df)+len(controls),historical_rows=len(old))


def intervals(g):
    settings=P["bootstrap"]
    base = g["normal"]
    mult,ix = boot.draws(base,settings["seed"],settings["draws"])
    ids = {k:np.asarray([ix[s] for s in v["scene"]]) for k,v in g.items() if k not in NORMALS[1:]}
    rows,cache = [],{}
    summary = table("summary").query("rule=='same_fp'").set_index("method")
    for m in ["match","static","fixed","shuffled","md","R_change"]:
        models = [m] if m in P["baselines"] else [f"{m}_{s}" for s in P["seeds"]]
        runs = []
        for k in models:
            cut = boot.limits(base[k],ids["normal"],mult,True)
            hits = {}
            for tag in ids:
                if tag=="normal":
                    continue
                x = g[tag][k]
                order = np.argsort(x)
                weights = mult[ids[tag][order]]
                cumulative = np.cumsum(weights,axis=0,dtype=np.int32)
                count = np.searchsorted(x[order],cut,side="right")
                below = np.where(count>0,cumulative[count-1,np.arange(len(count))],0)
                assert np.all(cumulative[-1]>0)
                hits[tag] = 1-below/cumulative[-1]
            runs.append({family:np.mean([hits[t] for t in tags],axis=0)
                         for family,tags in families(TARGET).items()})
        for family in families(TARGET):
            a = np.mean([item[family] for item in runs],axis=0)
            np.testing.assert_allclose(a[0],summary.loc[m,family],atol=1.e-9)
            cache[m,family] = a
            for ref in (["value"] if m=="match" else ["value","match_minus"]):
                v = a if ref=="value" else cache["match",family]-a
                low,high = np.quantile(v[1:],[.025,.975])
                rows.append(dict(method=m,stat=ref,source=family,point=v[0],low=low,high=high))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"intervals.csv",index=False,encoding="utf-8")
    print(df.round(5).to_string(index=False))


if __name__=="__main__":
    assert read(OUT/"finished.json")["freeze"]==digest(LOCK)
    g = scores()
    info = audit(g)
    print(info,flush=True)
    intervals(g)
    write(OUT/"audit.json",dict(**info,at=stamp(),code=digest(HERE/"audit.py"),
          lock=digest(LOCK),results={p.name:digest(p) for p in OUT.glob("*.csv")}))
