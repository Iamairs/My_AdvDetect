"""抽样重放保存后的输入和单图分数，核对身份、图像读法和批次无关性。"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import (S, TARGETS, b, check, stamp, hash_array, signatures, read, write, unpack)
from scoring074 import arrays, vectors, COLUMNS
from metrics074 import thresholds, ev, cal, REPORT
from run074 import Pace, cpu, runtime


@torch.inference_mode()
def replay(target,d,raw,pace):
    b.setup()
    reader,nets=cpu.cpu_models(target)
    stats=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
    normal=ev.normal(target)
    q=read(cal.DEST/target/"thresholds.json")
    tags=["normal", *ev.groups(target)]
    all_rows=[]
    for tag in tags:
        g=normal if tag=="normal" else unpack(ev.path(target,tag))
        if tag=="normal":
            x=raw
        else:
            full,a=ev.raw_group(target,tag,d,raw)
            loc={j:i for i,j in enumerate(a["ids"])}
            x=full[[loc[j] for j in g["ids"]]]
            if tag.startswith("q8__"):
                x=np.rint(x*255)/255
            check(hash_array(x)==read(ev.path(target,tag).with_suffix(".json"))["pixels"],(target,tag))
            del full
        ix=np.linspace(0,len(x)-1,S["verification_per_tag"],dtype=int)
        for i in ix:
            a=torch.from_numpy(x[i:i+1].copy())
            pace.check_cpu()
            fields=vectors(a,reader,nets)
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
    return all_rows


def run():
    lock=ev.complete()
    cpu.low_priority()
    d,raw,_=ev.bind(runtime())
    results=[]
    pace=Pace(d)
    for target in TARGETS:
        results.extend(replay(target,d,raw,pace))
    info=dict(at=stamp(),evaluation=lock,code=signatures("replay074.py"),n=len(results),device="cpu",
              archived_cuda=sum(s["archived_device"]=="cuda" for s in results),
              changed_alarms=sum(s["changed_alarm"] for s in results),
              changed_predictions=sum(s["saved_pred"]!=s["new_pred"] for s in results),
              worst=max(s["max_error"] for s in results),peak=pace.maximum,rest=pace.rest)
    write(REPORT/"replay.json",dict(**info,records=results))
    print(info,flush=True)


if __name__=="__main__":
    with threadpool_limits(cpu.C["threads"]):
        run()
