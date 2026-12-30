"""在 GPU 上重算先前存于 CPU 的普通图分数，固定原阈值核对报警。"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import OUT, BATCH, b, data, signatures, read, write, digest, hash_array, check, stamp, pack, unpack
from scoring074 import arrays, COLUMNS
from metrics074 import cal, ev, REPORT, thresholds, save, families, same_cap, auc, pool
from gpu074 import GPU, Pace, CFG, binding
from base074 import DEV, Readout, classifier
from scoring074 import probes

DEST=OUT/"device_check"
TARGET=CFG["device_check_target"]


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
            cpu_alarm=y>cuts
            gpu_alarm=x>cuts
            record[rule+"_delta"]=int(((cpu_alarm!=gpu_alarm)&eligible).sum())
            record[rule+"_cpu"]=int((cpu_alarm&eligible).sum())
            record[rule+"_cuda"]=int((gpu_alarm&eligible).sum())
            record[rule+"_all_changed"]=int((cpu_alarm!=gpu_alarm).sum())
        logs.append(record)
    return logs


def compare_ranks(score, old, new):
    """只替换正常参照分数，受扰图分数不动。分开检查并列和经验阈值。"""
    a,b=np.sort(old),np.sort(new)
    check(a.shape==b.shape and len(a)>0,"normal references")
    x,y=same_cap(a),same_cap(b)
    u,v=score>x,score>y
    return dict(n=len(score),old_fp=int((a>x).sum()),new_fp=int((b>y).sum()),
                old_hit=int(u.sum()),new_hit=int(v.sum()),changed=int((u!=v).sum()),
                old_auc=auc(score,a),new_auc=auc(score,b))


def gpu_metrics(rows,obs):
    records=[]
    ok=obs["fold"]>0
    for tags in families(TARGET).values():
        for tag in tags:
            saved=pool(ev.path(TARGET,tag))
            keep=saved["fold"]>0
            check(saved["cuda"][keep].all(),"expected GPU attack evaluation")
            for method in COLUMNS:
                r=compare_ranks(saved[method][keep],obs[method][ok],rows[method][ok])
                records.append(dict(target=TARGET,tag=tag,method=method,**r))
    return save("gpu_metrics",records)


def run():
    b.setup()
    lock=ev.complete()
    freeze=cal.frozen()
    check(read(ev.LOCK)["frozen"]==freeze,"locked before evaluation")
    target=TARGET
    q=read(cal.DEST/target/"thresholds.json")
    check(read(cal.path(target,"normal").with_suffix(".json")).get("device")=="cpu","source device")
    stamp_key=dict(frozen=freeze,device=DEV,code=signatures("device_check074.py"),
                   runtime=binding(),target=target,ref=digest(cal.path(target,"normal")))
    d=data()
    pace=Pace(d)
    pace()
    reader,nets=Readout(target,classifier(target)),probes()
    stats=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
    obs=ev.normal(target)
    x=d.clean("normal")
    check(hash_array(x)==read(cal.path(target,"normal").with_suffix(".json"))["pixels"],"original chips")
    np.testing.assert_array_equal(obs["ids"],np.arange(len(x)))
    step=BATCH*BATCH
    parts=[]
    for i in range(0,len(x),step):
        file=DEST/f"{i:05d}.npz"
        part=x[i:i+step]
        tag=dict(**stamp_key,start=i,images=hash_array(part))
        if file.with_suffix(".json").exists():
            record=unpack(file,tag)
        else:
            raw=GPU.capture(part,reader,nets,pace)
            record=arrays(raw,stats)
            pack(file,record,tag)
        print(stamp(),"ResNet18 GPU replay",i+len(part),len(x),pace.maximum,round(pace.rest,1),flush=True)
        parts.append({k:record[k] for k in COLUMNS+["pred","signed","z"]})
    rows={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    df=save("gpu_normal",diff(rows,obs,q))
    rates=gpu_metrics(rows,obs)
    info=dict(**stamp_key,at=stamp(),n=len(x),main=int((obs["fold"]>0).sum()),evaluation=lock,
       same_fp_changes=int(rates.changed.sum()),auc_delta_max=float(abs(rates.old_auc-rates.new_auc).max()),
       prediction_changes=int((rows["pred"]!=obs["pred"]).sum()),
       max_feature_error=float(abs(rows["signed"]-obs["signed"]).max()),
       max_logit_error=float(abs(rows["z"]-obs["z"]).max()),
       changed_alarms_main_fixed=int(df.fixed_delta.sum()),
       max_relative=float(df.rel_max.max()),cool_seconds=pace.rest,peak=pace.maximum)
    print(info,flush=True)
    write(REPORT/"gpu_normal.json",info)


if __name__=="__main__":
    with threadpool_limits(b.R["threads"]):
        run()
