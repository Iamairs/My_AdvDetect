"""Cross-check identities, source order statistics, independent ranks and failures."""
import csv
from pathlib import Path

import yaml
from scipy.stats import rankdata
from analyze99 import HERE, ROOT, RUNS, check, np, load_scores, panels, summary_groups, records, save
from inputs91 import FIELDS, digest, read, write

TARGET = ROOT/yaml.safe_load((HERE/"reader.yaml").read_text(encoding="utf-8"))["output"]
RUNS["cross"] = RUNS["r098"]/"交叉消融"
RUNS["plain"] = RUNS["r099"]/"无网络消融"
CORE = {"r097":["mean_1","mean_4","fixed_mean"],"r098":["end_1","end_4","variable_center","md_signed"],
        "r099":["one","deviation_3","deviation_21","raw_deviation","ratio_21"],
        "cross":["raw_end_class","raw_end","flow_end_class"],
        "plain":["scaled_3","scaled_21","scaled_uncentered_3","scaled_uncentered_21","direct_3"]}


def rates(neg,pos,cut,ref):
    x = np.concatenate([pos,neg])
    m,n = len(pos),len(neg)
    area = (rankdata(x)[:m].sum()-m*(m+1)/2)/(m*n)
    return np.array([area,(pos>cut).mean(),(pos>ref).mean()])


def inspect():
    TARGET.mkdir(exist_ok=True,parents=True)
    prior = None
    identity,findings,match_rows = {},[],[]
    baseline = {}
    for run,folder in RUNS.items():
        lock,data = load_scores(folder)
        check(len(data)==26 and sum(len(x["ids"]) for x in data.values())==13237,run)
        if prior is None:
            prior = data
        source = "values" if run in ("plain","cross") else "cal17"
        with np.load(folder/"source.npz",allow_pickle=False) as f:
            val = f[source]
        check(len(val)==409,run)
        np.testing.assert_array_equal(np.sort(val,axis=0)[389],lock["cuts"])
        for g,r in data.items():
            for k in FIELDS:
                np.testing.assert_array_equal(prior[g][k],r[k])
            check(np.isfinite(r["values"]).all(),g)
        identity[run] = {k:digest(folder/k) for k in
                          ("lock.json","evaluation.json","metrics.csv","summary.csv","normal.csv")}
        summary = {(r["method"],r["source"],r["conditions"]):r for r in records(folder/"summary.csv")}
        n = data["normal"]
        stats = {}
        for key in CORE[run]:
            j = lock["methods"].index(key)
            clean = n["values"][:,j]
            cut = np.partition(clean,777)[777]
            ref = lock["cuts"][j]
            hits = {g:r["values"][:,j]>cut for g,r in data.items()}
            check(hits["normal"].sum()==40,key)
            stats[key] = hits
            local = {}
            for src,attack,tag in panels():
                p = data[tag]
                check(np.all(p["label"]!=p["pred"]),tag)
                local[src,attack] = rates(clean,p["values"][:,j],cut,ref)
            if key=="md_signed":
                baseline=hits
            for src,condition,attacks in summary_groups():
                report = summary[key,src,condition]
                calculated = np.mean([local[src,t] for t in attacks],axis=0)
                np.testing.assert_allclose(calculated,[float(report[k]) for k in ("auroc","tpr5","fixed_tpr")],
                                           atol=1.e-10)
                if condition=="eight":
                    check(int(report["natural_fp"])==((clean>ref)&(n["label"]!=n["pred"])).sum(),key)
                    for tag,col in (("external","external_fpr"),("normal","fixed_fpr")):
                        np.testing.assert_allclose(float(report[col]),(data[tag]["values"][:,j]>ref).mean())
            if not baseline:
                continue
            for src,condition,attacks in summary_groups():
                tags = [t for s,k,t in panels() if s==src and k in attacks]
                before = np.concatenate([baseline[t] for t in tags])
                after = np.concatenate([hits[t] for t in tags])
                findings.append(dict(run=run,method=key,source=src,conditions=condition,n=len(after),
                   missed_md=(~before).sum(),found=(~before&after).sum(),lost=(before&~after).sum(),
                   missed=(~after).sum(),normal_added=(~baseline["normal"]&hits["normal"]).sum()))
        if run in ("r099","plain"):
            small,big = ("deviation_3","deviation_21") if run=="r099" else ("scaled_3","scaled_21")
            for g,pack in data.items():
                pred = pack["scaled_pred"] if run=="plain" else pack["choices"]
                a,b = stats[small][g],stats[big][g]
                new,loss = ~a&b,a&~b
                change = (pred!=pred[:,:1]).any(1)
                never = (pred!=pack["label"][:,None]).all(1)
                initial = (pred[:,[1,-1]]!=pred[:,:1]).any(1)
                match_rows.append(dict(run=run,group=g,n=len(pred),new=new.sum(),loss=loss.sum(),
                                  same_start=(~initial&new).sum(),unchanged=(~change&new).sum(),
                                  always_wrong=(never&new).sum(),new_switch=(new&change&~initial).sum()))
    save(TARGET/"paired.csv",findings)
    save(TARGET/"positions.csv",match_rows)
    write(TARGET/"audit.json",dict(hashes=identity,methods=CORE,conditions=26,observations=13237,
                                   auc="independent rank sum with averaged ties",code=digest(HERE/"audit99.py")))
    print("independent audit",len(identity),"runs",sum(map(len,CORE.values())),"methods")


if __name__=="__main__":
    inspect()
