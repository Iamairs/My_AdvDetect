"""Recount primary and secondary outcomes independently of the reporting functions."""
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from base061 import (write, read, check, digest, HERE, P, R, DEV, setup, source,
                     checked_model, paced, hash_array)
from evaluate061 import CANDIDATES, TEST, EVIDENCE, SIMPLE
from model061 import S, E, T
from report061 import load, REPORT, KEY, NEG
from split061 import WORK, group, partition


@torch.inference_mode()
def replay_classifier(r):
    """Compare plain, hook-free predictions and archived near ties for the scored cohort."""
    setup()
    d=source()
    d.P["thermal"]=T["thermal"].copy()
    pace=d.Pace()
    net=checked_model()
    raw=d.clean("normal")
    check_scenes=partition(d)["check"]
    out={}
    for tag in ("normal",*CANDIDATES,"external"):
        x,info=group(d,raw,tag,check_scenes)
        check(hash_array(x)==read(TEST/(tag+".json"))["pixels"],tag)
        labels=r[tag]["label"]
        np.testing.assert_array_equal(info["ids"],r[tag]["ids"])
        parts=[]
        for a in torch.from_numpy(x).split(R["batch"]):
            with paced(pace):
                parts.append(net(a.to(DEV)).cpu().numpy())
        logits=np.concatenate(parts)
        pred=logits.argmax(1)
        np.testing.assert_array_equal(pred,r[tag]["pred"])
        top=np.sort(logits,axis=1)[:,-2:]
        np.testing.assert_allclose(r[tag]["gap"],top[:,0]-top[:,1],atol=T["replay_tolerance"],rtol=1e-5)
        # For transferred images previous_pred is the source model, not an old target prediction.
        changed=(pred!=r[tag]["previous_pred"]) if tag!="transfer" else np.zeros(len(pred),bool)
        out[tag]=dict(n=len(pred),mismatch_archive=int(changed.sum()) if tag!="transfer" else None,
                      max_changed_gap=float(np.max(-r[tag]["gap"][changed],initial=0)),
                      prior_positive=int(r[tag]["previous"][changed].sum()),
                      raw_wrong=int((labels!=pred).sum()),used=int(r[tag]["used"].sum()),
                      changed_used=int((changed & r[tag]["used"]).sum()))
    return dict(conditions=out,peak=pace.maximum)


def counted(x,used):
    return np.count_nonzero(x & used)


def verify_bounds(x,misc,rule):
    n=len(x)
    if rule=="calibrated":
        i=math.ceil((n+1)*(1-E["alpha"]))
    else:
        i=n-math.floor(n*E["alpha"])
    c=sorted(float(v) for v in x)[i-1]
    check(abs(c-misc)<1e-11,"threshold changed")
    return c


def check_inputs(r):
    fit=read(WORK/"fit_inputs.json")
    a,b,c=map(lambda k:set(fit["scenes"][k]),("fit","cal","check"))
    check(not a&b and not a&c and not b&c, "overlapping scenes")
    check(a==set(fit["parents"]) and b==set(r["cal"]["scene"]) and
          c==set(r["normal"]["scene"]), "unexpected scenes")
    check(not set(fit["ids"])&set(r["normal"]["ids"]), "image reuse")
    for z,x in r.items():
        check(set(x["scene"]) <= (b if z=="cal" else c),z)
        check(len(set(x["ids"]))==len(x["ids"]), z)
    n=r["normal"]
    correct={i:l==p for i,l,p in zip(n["ids"],n["label"],n["pred"],strict=True)}
    for tag in CANDIDATES:
        item=r[tag]
        ok=np.array([correct[j] for j in item["ids"]])
        selected=ok & item["previous"] & (item["pred"]!=item["label"])
        np.testing.assert_array_equal(selected,item["used"])
        np.testing.assert_array_equal(selected & (item["qpred"]!=item["label"]),item["qkeep"])
    check(np.all(n["grid"]==0) and np.all(r["cal"]["grid"]==0),"quantization")


def inspect_rates(r):
    frame=pd.read_csv(REPORT/"rates.csv",encoding="utf-8",float_precision="round_trip")
    frac=frame[frame.tag.isin(list(r))]
    total=0
    for row in frac.itertuples():
        m=row.method if row.method in SIMPLE else f"{row.method}_{row.seed}"
        c=verify_bounds(r["cal" if row.rule=="calibrated" else "normal"][m],row.threshold,row.rule)
        a=r[row.tag]
        check(counted(a[m].astype(float)>c,a["used"])==row.k and a["used"].sum()==row.n,
              (row.method,row.tag,row.seed))
        if row.tag in CANDIDATES:
            y,x=a[m][a["used"]], r["normal"][m]
            independent=roc_auc_score(np.r_[np.ones(len(y)),np.zeros(len(x))],np.r_[y,x])
            np.testing.assert_allclose(independent,row.auc,rtol=0,atol=1.e-12)
            total+=1
    return len(frac),total


def verify_pairs(r,obs):
    rows=pd.read_csv(REPORT/"pair_win.csv",encoding="utf-8")
    for f in rows.itertuples():
        x=obs[f.tag]
        m=f"{f.method}_{f.seed}"
        p=x["pairs"]
        np.testing.assert_array_equal(x["ids"],r["normal"]["ids"][p])
        np.testing.assert_array_equal(x["scene"],r["normal"]["scene"][p])
        if f.tag.endswith("_full"):
            tag=f.tag.removesuffix("_full")
            np.testing.assert_allclose(x[m][:,:2],r[tag][m][p],atol=T["replay_tolerance"],rtol=1e-6)
        own=(x[m][:,0]+x[m][:,1])
        swap=(x[m][:,2]+x[m][:,3])
        check(int((own>swap).sum())==f.wins and int((own==swap).sum())==f.ties,"paired scores")
    return len(rows)


def manual_checks(r):
    n=r["normal"]
    j=r["transfer"]["used"] & r[S["fit"]]["used"]
    tab=pd.read_csv(REPORT/"same_inputs.csv",encoding="utf-8")
    for a in tab.itertuples():
        name=f"{a.method}_{a.seed}" if a.seed else a.method
        if a.rule=="equal_fpr":
            cutoff=np.sort(n[name])[::-1][int(len(n["ids"])*E["alpha"])]
        else:
            v=np.sort(r["cal"][name])
            cutoff=v[math.ceil((len(v)+1)*(1-E["alpha"]))-1]
        check(j.sum()==a.n and counted(r["transfer"][name]>cutoff,j)==a.transfer and
              counted(r[S["fit"]][name]>cutoff,j)==a.direct,"same base")
    limits=pd.read_csv(REPORT/"fpr_limits.csv",encoding="utf-8",float_precision="round_trip")
    for l in limits.itertuples():
        tags={"add_mult":["normal","gaussian4","speckle"],"standard":["normal"],
              "all":["normal",*NEG]}[l.panel]
        name=f"{l.method}_{l.seed}" if l.seed else l.method
        for tag in tags:
            scores=r[tag][name].astype(float)
            check((scores>l.cutoff).mean()<=E["alpha"],"joint cap")
        for tag in CANDIDATES:
            hits=np.mean(r[tag][name][r[tag]["used"]].astype(float)>l.cutoff)
            np.testing.assert_allclose(hits,getattr(l,tag),atol=1e-12)
    return len(tab),len(limits)


def within_image(r,pairs):
    # Post-hoc illustration on the shared subset of actual transfer successes.
    # Compare the two observed modifications of a single base, not a sum of four scores.
    records=[]
    for tag in (S["fit"],"transfer"):
        a=pairs[tag+"_full"]
        take=r["transfer"]["used"][a["pairs"]]
        for seed in T["seeds"]:
            key=f"{KEY}_{seed}"
            own=a[key][:,:2][take]
            other=a[key][:,2:][take]
            np.testing.assert_allclose(own,r[tag][key][a["pairs"]][take],
                                       atol=T["replay_tolerance"],rtol=1e-6)
            th=sorted(r["cal"][key])[math.ceil((len(r["cal"]["ids"])+1)*(1-E["alpha"]))-1]
            records.append(dict(seed=seed,tag=tag,n=len(own),threshold=th,
                                native_higher=int((own>other).sum()),
                                higher_but_missed=int(((own>other)&(own<=th)).sum()),
                                higher_alert=int(((own>other)&(own>th)).sum()),
                                median_own=np.median(own),median_swap=np.median(other)))
    pd.DataFrame(records).to_csv(REPORT/"within_image.csv",encoding="utf-8",index=False)


def main():
    r,pairs=load()
    check_inputs(r)
    replay=replay_classifier(r)
    case,aucs=inspect_rates(r)
    n=verify_pairs(r,pairs)
    paired,limits=manual_checks(r)
    within_image(r,pairs)
    report=read(REPORT/"decision.json")
    check(digest(EVIDENCE)==report["inputs"],"stale report")
    for f,h in report["files"].items():
        check(digest(REPORT/f)==h,f)
    check((report["passed"][KEY]>=E["gates"]["min_seeds"])==report["continue_recommended"],
          "gate mismatch")
    out=dict(counts=case,auc=aucs,correspondence=n,matched_inputs=paired,caps=limits,
             files={p.name:digest(p) for p in REPORT.glob("*.csv")},
             sources={p.name:digest(p) for p in HERE.iterdir() if p.suffix in (".py",".yaml")},
             model=P["model"],weight=P["weight"],evidence=digest(EVIDENCE),plain_forward=replay)
    write(REPORT/"audit.json",out)
    print({k:v for k,v in out.items() if not isinstance(v,dict)})


if __name__=="__main__":
    main()
