"""将跨模型来源和检测率分母分开，按车号查看已有报警。全部读取已锁定记录。"""
import numpy as np

from base074 import TARGETS, S, SEEDS, b, check, data, read, write, signatures, stamp
from metrics074 import ev, REPORT, panel, scope_of, thresholds, save, XFER, TAGS, alias


def counts(d,target,g):
    results=[]
    base=d.subset(target,"normal")
    for src in [target,*TARGETS[target]["sources"]]:
        source=d.subset(src,"normal")
        for tag in TAGS if src==target else XFER:
            name=tag if src==target else src+"__"+tag
            row=g[name]
            ctx=d.subset(src,tag)
            ids=ctx["ids"]
            in_scope=ctx["fold"]>0
            original=(source["pred"][ids]==ctx["label"]) & (base["pred"][ids]==ctx["label"])
            success=in_scope & ctx["success"].astype(bool)
            eligible=success & original
            check(np.isin(row["ids"],ids[eligible]).all(),"eligible")
            check(np.all(row["label"]!=row["pred"]),"misclassification")
            seen=read(ev.path(target,name).with_suffix(".json"))
            check(len(row["ids"])<=eligible.sum()<=seen["eligible"],"denominator")
            n=len(row["ids"])
            results.append(dict(target=target,tag=name,method=tag,source=src,
                scope_n=int(in_scope.sum()),correct_both=int((in_scope&original).sum()),
                original_success=int(success.sum()),eligible=int(eligible.sum()),
                target_success=n,scenes=len(np.unique(row["scene"])),rate=n/int(eligible.sum())))
    return results


def serial_counts(target,g,q):
    rows=[]
    peer,alt=alias(target)
    ordinary=g["normal"]
    for tag in ("normal","external"):
        x=g[tag]
        if tag=="external":
            pairs=sorted(set(zip(x["label"],x["serial"])))
            sub={str(k)+"_"+str(sn):(x["serial"]==sn)&(x["label"]==k) for k,sn in pairs}
            check(len(pairs)==12 and sum(v.sum() for v in sub.values())==len(x["ids"]),"vehicle count")
        else:
            sub={}
        for cl in (1,7):
            sub[str(cl)]=x["label"]==cl
        for key,mask in sub.items():
            label,_,serial=key.partition("_")
            cl=b.INFO["classes"][int(label)]
            ok=x["pred"]==x["label"]
            for method in [peer+"_joint",alt+"_joint","P_joint","F_joint","score_state","md"]:
                limit=thresholds(q,ordinary,method,"fixed")
                alarm=x[method]>limit[x["fold"]]
                rows.append(dict(target=target,group=tag,class_name=cl,serial=serial or "all",
                         method=method,n=int(mask.sum()),wrong=int((mask&~ok).sum()),alarm=int((mask&alarm).sum()),
                         correct_alarm=int((mask&alarm&ok).sum()),wrong_alarm=int((mask&alarm&~ok).sum())))
    return rows


def run():
    lock=ev.complete()
    sources=[]
    vehicles=[]
    d=data()
    for t in TARGETS:
        full,q=panel(t)
        g=scope_of(full,"confirm")
        sources.extend(counts(d,t,g))
        vehicles.extend(serial_counts(t,g,q))
    df=save("input_counts",sources)
    save("vehicle_counts",vehicles)
    print(df[["target","tag","original_success","eligible","target_success","scenes"]].to_string(index=False))
    write(REPORT/"input_checks.json",dict(at=stamp(),evaluation=lock,seed=SEEDS[0],
                                        code=signatures("context074.py")))


if __name__=="__main__":
    run()
