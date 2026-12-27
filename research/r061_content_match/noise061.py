"""Retrospective stress test. All cutoffs here are chosen on the check set, never for deployment."""
from pathlib import Path
import numpy as np

from report061 import load, threshold, table, REPORT, NETS, KEY, split_name, NEG
from diagnostic061 import group_bootstrap, spread
from evaluate061 import METHODS, CANDIDATES
from base061 import check, write, digest
from model061 import S, T, E

FAMILIES = {
    "standard":["normal"],
    "add_mult":["normal","gaussian4","speckle"],
    "all":["normal",*NEG],
}


def capped(r):
    for name in METHODS:
        limits={tag:threshold(r[tag][name],"equal_fpr") for tag in FAMILIES["all"]}
        for rule,neg in FAMILIES.items():
            binding=max(neg, key=limits.get)
            th=limits[binding]
            row=dict(**split_name(name),panel=rule,cutoff=th,binding=binding)
            for tag,a in r.items():
                if tag=="cal":
                    continue
                y=a[name][a["used"]]
                row[tag]=float(np.mean(y>th))
                if tag in neg:
                    check(row[tag]<=E["alpha"], "excess")
            yield row


def shifts(r):
    variants=[(KEY,"conditional_bce"),(KEY,"plain_rank"),(KEY,"plain_bce"),("plain_rank","plain_bce")]
    for rule,origin in zip(E["rules"],["cal","normal"],strict=True):
        for i,tag in enumerate(["normal",*NEG,*CANDIDATES]):
            a=r[tag]
            use=a["used"]
            ww=group_bootstrap(a["scene"][use],E["seed"]+i)
            hits={}
            for mode in NETS:
                cols=[]
                for seed in T["seeds"]:
                    m=f"{mode}_{seed}"
                    cols.append(a[m][use]>threshold(r[origin][m],rule))
                hits[mode]=np.array(cols).T.mean(1)
            for name,baseline in variants:
                diff=hits[name]-hits[baseline]
                x,lo,hi=spread(diff,ww)
                yield dict(method=name,baseline=baseline,rule=rule,tag=tag,n=int(use.sum()),
                           treated=hits[name].mean(),base=hits[baseline].mean(),difference=x,
                           lo=lo,hi=hi)


def fpr_at_recall(r):
    # Achievable extra margin on classic direct PGD; no status assigned to transfer here.
    for name in METHODS:
        p=r[S["fit"]]
        positive=np.sort(p[name][p["used"]])[::-1]
        retain=int(np.ceil((1-E["alpha"])*len(positive)))
        t=np.nextafter(float(positive[retain-1]),-np.inf)
        hit=(positive.astype(float)>t).sum()
        check(hit>=retain,"tied scores")
        row=dict(**split_name(name),cutoff=t,direct=int(hit),total=len(positive))
        for tag in FAMILIES["all"]:
            row[tag]=np.mean(r[tag][name].astype(float)>t)
        yield row


def main():
    r,_=load()
    capped_frame=table("fpr_limits",capped(r))
    changes=table("control_delta",shifts(r))
    floor=table("recall_matched",fpr_at_recall(r))
    for label in ("add_mult","all"):
        print(label,capped_frame[capped_frame.panel==label].groupby("method")[
              CANDIDATES].mean().round(3).to_string())
    print("Matched recall",floor.groupby("method")[FAMILIES["all"]].mean().round(3).to_string())
    sub=changes[(changes.rule=="equal_fpr")&(changes.method==KEY)&(changes.baseline=="conditional_bce")]
    print(sub[["tag","treated","base","difference","lo","hi"]].round(3).to_string(index=False))
    write(REPORT/"stress.json",dict(sources=digest(Path(__file__)),
          inputs=[digest(Path(__file__).with_name(f)) for f in ["network.yaml","report061.py","diagnostic061.py"]],
          derived={n:digest(REPORT/(n+".csv")) for n in ["fpr_limits","control_delta","recall_matched"]}))


if __name__=="__main__":
    main()
