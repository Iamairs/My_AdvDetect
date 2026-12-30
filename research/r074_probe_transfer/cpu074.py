"""只做 CPU 推理，不修改目标网络、已拟合的统计量、GPU 频率或保护温度。"""
import ctypes
import os
import time

import numpy as np
import torch
import yaml

from base074 import (CFG, HERE, ROOT, S, OUT, SEEDS, TARGETS, BATCH, b, h, op, data, Readout,
                     path_for, check, digest, read, write, stamp, hash_array, signatures, pack, unpack)
from advdetect.models.mstar import MstarClassifier
from scoring074 import PROBES, COLUMNS, arrays, vectors, model_ids
import calibrate074 as cal
from train074 import trained

C = yaml.safe_load((HERE/"compute.yaml").read_text(encoding="utf-8"))
check(C["cpu_batch"]==BATCH and C["gpu_limit"]==b.RUN["thermal"]["limit"], "runtime protocol")


def low_priority():
    if os.name=="nt":
        ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
        process=ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess())
        check(ctypes.windll.kernel32.SetPriorityClass(process,0x4000)!=0,"below normal")
    torch.set_num_threads(C["threads"])


def cpu_models(target):
    low_priority()
    spec=TARGETS[target]
    path=ROOT/spec["checkpoint"]
    check(digest(path)==spec["sha"],target)
    net=MstarClassifier(torch.load(path,map_location="cpu",weights_only=True)).eval().requires_grad_(False)
    check(net.classes==b.INFO["classes"] and net.architecture==spec["architecture"],"classifier")
    probes={}
    for name,(seed,probe) in PROBES.items():
        if probe=="fixed":
            probes[name]=None
            continue
        path=path_for(seed,probe)
        required = CFG["training"]["archived"][seed] if probe=="resnet18" else read(path.with_suffix(".json"))["sha"]
        check(digest(path)==required, name)
        m=op.BlindCentre()
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        probes[name]=m.eval().requires_grad_(False)
    return Readout(target,net),probes


def batches(x):
    for i in range(0,len(x),BATCH):
        a=torch.from_numpy(x[i:i+BATCH].copy())
        n=len(a)
        if n<BATCH:
            a=torch.cat([a,a[-1:].expand(BATCH-n,-1,-1,-1)])
        yield a,n


@torch.inference_mode()
def cpu_capture(x,reader,nets):
    parts=[]
    for a,n in batches(x):
        row=vectors(a,reader,nets)
        parts.append({k:v[:n].clone() for k,v in row.items()})
    return {k:torch.cat([r[k] for r in parts]) for k in parts[0]}


def parity(reader,nets,stats,d):
    # 比普通开发图，不打开任何攻击记录。
    target=reader.target
    ref=unpack(cal.path(target,"dev"),dict(target=target,tag="dev"))
    a=d.clean("dev")[ref["ids"][:C["cpu_reference_batch"]]]
    obs=arrays(cpu_capture(a,reader,nets),stats)
    tol=C["cpu_replay"]
    err={}
    for name,kind in (("signed","feature_abs"),("z","logits_abs")):
        diff=float(abs(obs[name]-ref[name][:len(a)]).max())
        check(diff<tol[kind],(target,name,diff))
        err[name]=diff
    np.testing.assert_array_equal(obs["pred"],ref["pred"][:len(a)])
    for k in COLUMNS:
        np.testing.assert_allclose(obs[k],ref[k][:len(a)],atol=tol["score_abs"],
                                   rtol=tol["score_relative"],err_msg=k)
    err["n"]=len(a)
    return err


def finish():
    if cal.LOCK.exists():
        print(cal.frozen())
        return
    start=time.monotonic()
    check(trained()==C["training"],"training")
    spec=cal.recipe()
    cal.verify("vgg19",spec)
    d=data()
    target="resnet18"
    reader,nets=cpu_models(target)
    root=cal.DEST/target
    stats=torch.load(root/"fit.pt",map_location="cpu",weights_only=True)
    checks=parity(reader,nets,stats,d)
    print(stamp(),"before final calibration",checks,flush=True)
    record=signatures("compute.yaml","cpu074.py")
    layout=cal.normal_layout(d)
    x=d.clean("normal")
    src=unpack(cal.path(target,"cal17"),dict(recipe=spec,target=target))
    labels=unpack(cal.path(target,"fit"),dict(recipe=spec,target=target))
    # 缺测标签只用于判别分类对错，网络与阈值只依赖行内数据及独立校准图。
    check(len(labels["label"])==512 and len(src["label"])==409,"ordinary")
    parts=[]
    chunk=BATCH*C["checkpoint_batches"]
    for i in range(0,len(x),chunk):
        vals=x[i:i+chunk]
        file=cal.DEST/"cpu"/f"{i:05d}.npz"
        token=dict(recipe=spec,code=record,stats=digest(root/"fit.pt"),pixels=hash_array(vals),i=i)
        if file.with_suffix(".json").exists():
            block=unpack(file,token)
        else:
            block=arrays(cpu_capture(vals,reader,nets),stats)
            pack(file,block,token)
        parts.append(block)
        print(stamp(),"ordinary",i+len(vals),"/",len(x),"s",round(time.monotonic()-start),flush=True)
    group=dict(**{k:np.concatenate([r[k] for r in parts]) for k in parts[0]},**layout)
    q=cal.thresholds(dict(normal=group,cal17=src),b.split(d)["cal"])
    old={}
    for seed,key in zip(SEEDS,["R","R2"],strict=True):
        for name,file,ref in (("response",h.DST/str(seed)/"limits.json","sensor"),
                             ("joint",op.OUT/"conditional"/str(seed)/"limits.json","sensor_score_joint")):
            prev=read(file)["limits"]
            for k,label in (("pilot","cal"),("source","cal17")):
                for r,suffix in (("fixed","main"),("strict","strict")):
                    a=q["limits"][k][r][key+"_"+name]
                    c=prev[label+"_"+suffix][ref]
                    np.testing.assert_allclose(a,c,rtol=2e-5,atol=1e-7)
                    old["_".join([key,name,k,r])]=abs(a-c)
    check(not cal.LOCK.exists() and spec==cal.recipe(),"locked or modified")
    pack(cal.path(target,"normal"),group,dict(recipe=spec,target=target,tag="normal",pixels=hash_array(x),
                                              n=len(x),device="cpu",runtime=record))
    hashes={f.name:digest(f) for f in root.iterdir() if f.name!="thresholds.json"}
    write(root/"thresholds.json",dict(**q,target=target,recipe=spec,at=stamp(),checks=checks,
                     counts=model_ids(nets),artifacts=hashes,previous_limit_errors=old,runtime=record))
    cal.verify(target,spec)
    write(cal.LOCK,dict(recipe=spec,at=stamp(),targets={k:digest(cal.DEST/k/"thresholds.json") for k in TARGETS},
                      runtime=record,execution="GPU for fit, dev, cal17 and VGG19. ResNet18 normal on CPU."))
    print(stamp(),"frozen",cal.frozen(),max(old.values()),flush=True)


if __name__=="__main__":
    low_priority()
    finish()
