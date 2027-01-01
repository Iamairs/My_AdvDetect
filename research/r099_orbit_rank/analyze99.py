"""Only post-lock inference records are read below. No new scores are fitted."""
import csv
import argparse
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"r091_feature_dynamics"))
from inputs91 import np, load_scores, check, indices, S, panels, summary_groups, save
from compare91 import equal_sides

Q = yaml.safe_load((HERE/"analysis.yaml").read_text(encoding="utf-8"))
RUNS = {key: ROOT/value for key,value in Q["runs"].items()}


def records(file):
    with file.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def details(rname, pair):
    dest = RUNS[rname]
    lock,data = pair
    keys = lock["methods"]
    fixed = np.array(lock["cuts"])
    feature = Q["anchor"]
    neg = data["normal"]["values"]
    cuts = indices(neg,S["alpha"])
    check(len(data) == 26 and len(neg) == 818, "conditions")
    idx = keys.index(feature)
    low = neg[:,idx] <= cuts[idx]
    nviews = 21 if rname == "r099" else 9
    seq = Q["series"][rname]
    stats, nearby, by_item = [],[],{}
    base = [keys.index(v) for v in [feature]+seq]
    for src,attack,tag in panels():
        row = data[tag]
        val = row["values"]
        mask = val[:,idx] <= cuts[idx]
        # Report consistency for the path itself. Fixed/raw/linear controls have their own views.
        byte = row["byte_pred"] != row["label"]
        for method in seq:
            j = keys.index(method)
            start = {"fixed_mean":9,"raw_rotation":9,"linear":17}.get(method,1)
            choices = row["choices"][:,start:start+nviews-1]
            no_flip = (choices == row["pred"][:,None]).all(1)
            wrong = (choices != row["label"][:,None]).all(1)
            hit = val[:,j] > cuts[j]
            orig = data["normal"]
            nat = orig["label"] != orig["pred"]
            stats.append(dict(source=src,attack=attack,method=method,n=len(hit),
                 fp5=int((neg[:,j]>cuts[j]).sum()),tp5=int(hit.sum()),
                 nat_fp5=int((neg[nat,j]>cuts[j]).sum()),fixed_tp=int((val[:,j]>fixed[j]).sum()),
                 missed_md=int(mask.sum()),found=int((hit & mask).sum()),lost=int((~hit & ~mask).sum()),
                 normal_low=int(low.sum()),normal_alarm=int((neg[low,j]>cuts[j]).sum()),
                 same=int(no_flip.sum()),same_tp=int((hit & no_flip).sum()),
                 incorrect=int(wrong.sum()),incorrect_tp=int((hit & wrong).sum()),
                 byte_fail=int(byte.sum()),byte_common_tp=int((hit & byte).sum())))
        anchors = dict(md=[idx],early=[keys.index(Q["segment"][rname][0])])
        anchors["md_and_early"] = anchors["md"]+anchors["early"]
        if "low_margin" in keys:
            anchors["margin"] = [keys.index("low_margin")]
            anchors["md_and_margin"] = anchors["md"]+anchors["margin"]
        for name,a in anchors.items():
            i,j,w = equal_sides(val[:,a],neg[:,a],Q["side"])
            g = val[i,None,:].astype(float)-neg[j]
            win = (((g>0)+.5*(g==0))*w[:,:,None]).sum(1)
            # Ties may exist in model outputs. Record checked empirical balance.
            by_item[src,attack,name] = (len(val),row["ids"][i],row["scene"][i],win,(w>0).sum())
    save(dest/"explain.csv",stats)
    for src,cond,attacks in [(s,a,[a]) for s,a,_ in panels()]+list(summary_groups()):
        for name in anchors:
            subset = [by_item[src,a,name] for a in attacks]
            count,ids,scenes,win,n_pairs = zip(*subset)
            win = np.concatenate(win)[:,base]
            vals = np.mean(win,axis=0) if len(win) else [""]*len(base)
            nearby.append(dict(source=src,conditions=cond,match=name,n=sum(count),matched=len(win),
                          distinct=len(np.unique(np.concatenate(ids))),scenes=len(np.unique(np.concatenate(scenes))),
                          pairs=sum(n_pairs),**dict(zip([feature]+seq,vals))))
            if cond == "eight":
                display = [feature,*Q["segment"][rname]]
                print(rname,name,len(win),{k:round(100*nearby[-1][k],2) for k in display if nearby[-1][k]!=""})
    save(dest/"matched.csv",nearby)


def subgroup_counts(rname):
    directory = RUNS[rname]
    lock,data = load_scores(directory)
    summ = records(directory/"summary.csv")
    masks = records(directory/"explain.csv")
    rows = []
    for rec in summ:
        m = rec["method"]
        if m not in Q["series"][rname]:
            continue
        attacks = next(a for s,k,a in summary_groups() if s == rec["source"] and k == rec["conditions"])
        use = [v for v in masks if v["source"] == rec["source"] and v["attack"] in attacks and v["method"] == m]
        check(len(use) == len(attacks),"attack rows")
        base = dict(method=m,source=rec["source"],conditions=rec["conditions"])
        for k in ("n","tp5","missed_md","found","lost","same","same_tp","incorrect","incorrect_tp",
                  "byte_fail","byte_common_tp"):
            base[k] = sum(int(v[k]) for v in use)
        for k in ("fp5","nat_fp5","normal_low","normal_alarm"):
            base[k] = int(use[0][k])
        base["common_rate"] = np.mean([int(v["byte_common_tp"])/int(v["byte_fail"]) for v in use
                                       if int(v["byte_fail"])>0])
        base["common_conditions"] = sum(int(v["byte_fail"])>0 for v in use)
        rows.append(base)
    save(directory/"subgroups.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",choices=list(RUNS))
    for name in parser.parse_args().runs:
        details(name,load_scores(RUNS[name]))
        subgroup_counts(name)
