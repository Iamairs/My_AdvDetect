"""抽样重放保存后的输入和单图分数，核对身份、图像读法和批次无关性。"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import (S, TARGETS, b, check, stamp, hash_array, signatures, read, write, unpack)
from scoring074 import arrays, vectors, COLUMNS
from metrics074 import thresholds, ev, cal, REPORT
from gpu074 import Pace, runtime, GPU
from base074 import DEV, Readout, classifier, paced, BATCH
from scoring074 import probes


@torch.inference_mode()
def replay(target,d,raw,pace):
    b.setup()
    pace()
    reader,nets=Readout(target,classifier(target)),probes()
    stats=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
    normal=ev.normal(target)
    q=read(cal.DEST/target/"thresholds.json")
    tags=["normal", *ev.groups(target)]
    all_rows=[]
    cross=[]
    for tag in tags:
        g=normal if tag=="normal" else unpack(ev.path(target,tag))
        if tag=="normal":
            x=raw
        else:
            full,a=ev.raw_group(target,tag,d,raw)
            loc={j:i for i,j in enumerate(a["ids"])}
            x=full[[loc[j] for j in g["ids"]]]
            check(hash_array(x)==read(ev.path(target,tag).with_suffix(".json"))["pixels"],(target,tag))
            del full
        if "cuda" in g and not g["cuda"].all():
            # 对之前由 CPU 评价的每个条件另取一整批、等间隔的原始行，不依赖检测分数。
            base=np.flatnonzero((g["cuda"]==0)&(g["fold"]>0))
            if len(base):
                pts=base[np.linspace(0,len(base)-1,min(len(base),BATCH),dtype=int)]
                fresh=arrays(GPU.capture(x[pts],reader,nets,pace),stats)
                disagreements=0
                for method in COLUMNS:
                    limits=thresholds(q,normal,method,"fixed")[g["fold"][pts]]
                    disagreements+=int(((fresh[method]>limits)!=(g[method][pts]>limits)).sum())
                cross.append(dict(target=target,tag=tag,n=len(pts),ids=g["ids"][pts].tolist(),
                    pred_delta=int((fresh["pred"]!=g["pred"][pts]).sum()),changed=disagreements,
                    logit_error=float(abs(fresh["z"]-g["z"][pts]).max())))
        ix=np.linspace(0,len(x)-1,S["verification_per_tag"],dtype=int)
        for i in ix:
            a=torch.from_numpy(x[i:i+1].copy())
            with paced(pace):
                fields=vectors(a.to(DEV),reader,nets,pace)
            fields={k:v.cpu() for k,v in fields.items()}
            one=arrays(fields,stats)
            logged=dict(target=target,tag=tag,image_id=int(g["ids"][i]),fold=int(g["fold"][i]),
                        archived_device=("cuda" if g["cuda"][i] else "cpu") if "cuda" in g else
                        read(cal.path(target,"normal").with_suffix(".json")).get("device","cuda"))
            diff={k:float(abs(one[k][0]-g[k][i])/max(1.e-6,abs(float(g[k][i])))) for k in COLUMNS}
            deviations=0
            for method in COLUMNS:
                t=thresholds(q,normal,method,"fixed")[g["fold"][i]]
                deviations+=int((one[method][0]>t)!=(g[method][i]>t))
            # 极近边界的类别差异另存。检测器分数不读取反射后的类别。
            logged.update(max_error=max(diff.values()),max_field=max(diff,key=diff.get),
               changed_alarm=deviations,new_pred=int(one["pred"][0]),saved_pred=int(g["pred"][i]),
               max_logit_error=float(abs(one["z"][0]-g["z"][i]).max()))
            all_rows.append(logged)
        print(stamp(),target,tag,len(ix),"max relative",max(s["max_error"] for s in all_rows[-len(ix):]),
              "alerts",sum(s["changed_alarm"] for s in all_rows),flush=True)
    return all_rows,cross


def run():
    lock=ev.complete()
    d,raw,_=ev.bind(runtime())
    results=[]
    extra=[]
    pace=Pace(d)
    for target in TARGETS:
        a,c=replay(target,d,raw,pace)
        results.extend(a)
        extra.extend(c)
        torch.cuda.empty_cache()
    info=dict(at=stamp(),evaluation=lock,code=signatures("replay074.py"),n=len(results),device=DEV,
              cross_device_n=sum(r["n"] for r in extra),
              cross_device_alarm_changes=sum(r["changed"] for r in extra),
              cross_device_pred_changes=sum(r["pred_delta"] for r in extra),
              archived_cuda=sum(s["archived_device"]=="cuda" for s in results),
              changed_alarms=sum(s["changed_alarm"] for s in results),
              changed_predictions=sum(s["saved_pred"]!=s["new_pred"] for s in results),
              worst=max(s["max_error"] for s in results),peak=pace.maximum,rest=pace.rest)
    write(REPORT/"replay.json",dict(**info,records=results,earlier_cpu=extra))
    print(info,flush=True)


if __name__=="__main__":
    with threadpool_limits(b.R["threads"]):
        run()
