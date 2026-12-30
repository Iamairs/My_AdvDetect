"""VGG19 普通图在 CPU 上重算。保留 GPU 阈值，核对每个判决，禁止用重放换阈值。"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import OUT, BATCH, b, data, signatures, read, write, digest, hash_array, check, stamp, pack, unpack
from scoring074 import arrays, COLUMNS
from metrics074 import cal, ev, REPORT, thresholds, save
from run074 import cpu, Pace, runtime

DEST=OUT/"device_check"
TARGET="vgg19"


def diff(rows,ref,q):
    eligible=ref["fold"]>0
    logs=[]
    for name in COLUMNS:
        x=rows[name].astype(float)
        y=ref[name].astype(float)
        ad=np.abs(x-y)
        rd=ad/np.maximum(np.abs(y),1.e-12)
        record=dict(target=TARGET,method=name,n=len(y),main=int(eligible.sum()),
                    abs_max=ad.max(),rel_max=rd.max(),rel_p99=np.quantile(rd,.99),
                    rel_median=np.median(rd),worst_id=int(ref["ids"][rd.argmax()]))
        for rule in ["fixed","strict","source","source_strict"]:
            cuts=thresholds(q,ref,name,rule)[ref["fold"]]
            cpu_alarm=x>cuts
            gpu_alarm=y>cuts
            record[rule+"_delta"]=int(((cpu_alarm!=gpu_alarm)&eligible).sum())
            record[rule+"_cpu"]=int((cpu_alarm&eligible).sum())
            record[rule+"_cuda"]=int((gpu_alarm&eligible).sum())
            record[rule+"_all_changed"]=int((cpu_alarm!=gpu_alarm).sum())
        logs.append(record)
    return logs


def run():
    b.setup()
    cpu.low_priority()
    freeze=cal.frozen()
    check(read(ev.LOCK)["frozen"]==freeze,"locked before evaluation")
    target=TARGET
    q=read(cal.DEST/target/"thresholds.json")
    stamp_key=dict(frozen=freeze,device="cpu",code=signatures("device_check074.py"),
                   runtime=runtime(),target=target,ref=digest(cal.path(target,"normal")))
    d=data()
    reader,nets=cpu.cpu_models(target)
    pace=Pace(d)
    stats=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
    obs=ev.normal(target)
    x=d.clean("normal")
    check(hash_array(x)==read(cal.path(target,"normal").with_suffix(".json"))["pixels"],"original chips")
    np.testing.assert_array_equal(obs["ids"],np.arange(len(x)))
    step=BATCH*cpu.C["checkpoint_batches"]
    parts=[]
    for i in range(0,len(x),step):
        file=DEST/f"{i:05d}.npz"
        part=x[i:i+step]
        tag=dict(**stamp_key,start=i,images=hash_array(part))
        if file.with_suffix(".json").exists():
            record=unpack(file,tag)
        else:
            pieces=[]
            for a,n in cpu.batches(part):
                pace.check_cpu()
                chunk=cpu.cpu_capture(a.numpy(),reader,nets)
                pieces.append({k:v[:n] for k,v in chunk.items()})
            raw={k:torch.cat([p[k] for p in pieces]) for k in pieces[0]}
            record=arrays(raw,stats)
            pack(file,record,tag)
        print(stamp(),"VGG19 CPU replay",i+len(part),len(x),pace.maximum,round(pace.rest,1),flush=True)
        parts.append({k:record[k] for k in COLUMNS+["pred","signed","z"]})
    rows={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    df=save("cpu_normal",diff(rows,obs,q))
    info=dict(**stamp_key,at=stamp(),n=len(x),main=int((obs["fold"]>0).sum()),
       prediction_changes=int((rows["pred"]!=obs["pred"]).sum()),
       max_feature_error=float(abs(rows["signed"]-obs["signed"]).max()),
       max_logit_error=float(abs(rows["z"]-obs["z"]).max()),
       changed_alarms_main_fixed=int(df.fixed_delta.sum()),
       max_relative=float(df.rel_max.max()),cool_seconds=pace.rest,peak=pace.maximum)
    print(info,flush=True)
    write(REPORT/"cpu_normal.json",info)


if __name__=="__main__":
    with threadpool_limits(cpu.C["threads"]):
        run()
