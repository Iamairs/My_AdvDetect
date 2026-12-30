"""仅核查历史成功与重放仍错的分母差异。边界样本不用于更新任何检测量。"""
import numpy as np

from base074 import TARGETS, S, check, stamp, digest, read, write, signatures, data
from metrics074 import ev, cal, REPORT, save, pool, thresholds, alias

KINDS=["response","joint","change"]
RULES=["fixed","same_fp"]


def margins(target,tag,meta,full,saved,d):
    history=d.subset(target,tag)
    zero=read(cal.DEST/target/"thresholds.json")["cal_ids"]["pilot"]
    baseline=history["ids"]
    mask=(history["success"].astype(bool)&~np.isin(baseline,zero)&
          (full["pred"][baseline]==history["label"]))
    ids=baseline[mask]
    check(len(ids)==meta["prepass_n"]==meta["eligible"],"replay ids")
    removed=np.isin(ids,meta.get("removed_ids",[]))
    np.testing.assert_array_equal(ids[~removed],saved["ids"])
    np.testing.assert_array_equal(ids[removed],meta.get("removed_ids",[]))
    result={"main":int((full["fold"][ids]>0).sum()),"pilot":int((full["fold"][ids]==0).sum())}
    if not meta["prediction_disagreement"]:
        check(not removed.any(),"replay count")
        return result
    parts=[]
    pos=0
    for p in sorted((ev.DEST/"segments"/target/tag).glob("*.npz")):
        record=read(p.with_suffix(".json"))
        check(record["freeze"]==meta["freeze"] and record["start"]==pos and
              record["sha256"]==digest(p) and record["target"]==target and record["tag"]==tag,p)
        with np.load(p,allow_pickle=False) as r:
            parts.append(r["z"])
        pos+=len(parts[-1])
    z=np.concatenate(parts)
    check(len(z)==len(ids),"raw predictions")
    np.testing.assert_array_equal(z[~removed],saved["z"])
    pred=z.argmax(1)
    np.testing.assert_array_equal(pred==history["label"][mask],removed)
    mismatch=pred!=history["pred"][mask]
    check(mismatch.sum()==meta["prediction_disagreement"],"historical predictions")
    ordered=np.sort(z,axis=1)
    gap=ordered[:,-1]-ordered[:,-2]
    for scope,ix in [("main",full["fold"][ids]>0),("pilot",full["fold"][ids]==0)]:
        pick=mismatch&ix
        result[scope+"_changed"]=int(pick.sum())
        if pick.any():
            result[scope+"_max_gap"]=float(gap[pick].max())
            result[scope+"_median_gap"]=float(np.median(gap[pick]))
    return result


def target_rows(target,d):
    q=read(cal.DEST/target/"thresholds.json")
    n=pool(cal.path(target,"normal"))
    clean={k:v[n["fold"]>0] for k,v in n.items()}
    pairs=[]
    for tag in S["conditions"]:
        path=ev.path(target,tag)
        meta=read(path.with_suffix(".json"))
        check(meta["freeze"]==digest(ev.LOCK) and digest(path)==meta["sha256"],"history")
        a=pool(path)
        main=a["fold"]>0
        stats=margins(target,tag,meta,n,a,d)
        kept=int(main.sum())
        missing=stats["main"]-kept
        check(missing>=0 and stats["pilot"]-(~main).sum()+missing==meta["recovered_on_replay"],"n")
        for kind in KINDS:
            for rule in RULES:
                hits=[]
                for probe in alias(target):
                    key=probe+"_"+kind
                    cut=thresholds(q,clean,key,rule)[a["fold"]]
                    hits.append(int(((a[key]>cut)&main).sum()))
                delta=hits[0]-hits[1]
                # 两组在原先恢复正确的每一行上，命中差只可能是 −1、0、+1。
                pairs.append(dict(target=target,tag=tag,rule=rule,kind=kind,**stats,
                       kept=kept,excluded=missing,own=hits[0],swapped=hits[1],
                       difference=delta/kept,low=(delta-missing)/stats["main"],high=(delta+missing)/stats["main"]))
    return pairs


def run():
    lock=ev.complete()
    d=data()
    rows=[]
    for target in TARGETS:
        rows.extend(target_rows(target,d))
    df=save("boundary",rows)
    print(df[(df.rule=="fixed")&(df.kind=="joint")].to_string(index=False))
    print(df.groupby(["target","kind","rule"])[["difference","low","high"]].mean().round(6))
    write(REPORT/"boundary.json",dict(evaluation=lock,at=stamp(),code=signatures("boundary074.py"),
                                    n=len(df),use="sensitivity bounds only"))


if __name__=="__main__":
    run()
