"""从已验证的分段继续，只用 GPU 作网络前向。无 CPU 回退，也不启动取整实验。"""
import time

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from base074 import (HERE, TARGETS, S, b, classifier, Readout, check, stamp, signatures, digest,
                     read, write, paced, DEV, BATCH)
from scoring074 import probes, capture, arrays, COLUMNS
import scope074 as ev
from run074 import runtime, Pace as Sensor
import calibrate074 as cal

CFG=yaml.safe_load((HERE/"gpu.yaml").read_text(encoding="utf-8"))
check(CFG["gpu_limit"]==b.RUN["thermal"]["limit"] and CFG["target_device"]==DEV=="cuda","device")
check(not CFG["cpu_fallback"] and CFG["no_storage"] and CFG["snapshot_batch"]==BATCH,"gpu only")
RECORD=ev.DEST/"gpu_only.json"


class Pace(Sensor):
    def __init__(self,d):
        super().__init__(d)
        self.report=0
        self.queue=ev.DEST/"gpu_wait.json"
        check(torch.cuda.is_available() and self.monitor.api is not None,"GPU temperature unavailable")

    def __call__(self):
        if time.monotonic()-self.last < b.RUN["thermal"]["interval"]:
            return
        while True:
            self.last=time.monotonic()
            value=self.temperature()
            if value<=CFG["gpu_limit"]:
                return
            if self.last-self.report>=CFG["status_seconds"]:
                self.report=self.last
                write(self.queue,dict(at=stamp(),temperature=value,seconds=self.rest,peak=self.maximum))
            time.sleep(b.RUN["thermal"]["pause"])
            self.rest+=time.monotonic()-self.last


class GPU:
    @staticmethod
    def capture(x,reader,nets,pace):
        v=capture(x,reader,nets,pace)
        v["cuda"]=torch.ones(len(x),dtype=torch.int8)
        return v

    @staticmethod
    def classify(net,x,pace):
        return ev.full.predictions(net,x,pace)

    def __init__(self,reader,nets):
        # 引擎从这个历史属性取前向对象，实际参数均在 CUDA。
        self.cpu=reader,nets
        for model in [reader.net,*nets.values()]:
            if model is not None:
                check(all(p.is_cuda for p in model.parameters()),"CPU model")


def binding():
    ev.require_unchanged()
    return dict(scope=digest(ev.NOTICE),freeze=digest(ev.LOCK),runtime=runtime(),
                code=signatures("gpu074.py","gpu.yaml"))


def earlier():
    return {f.relative_to(ev.DEST).as_posix():digest(f)
            for f in sorted((ev.DEST/"segments").glob("*/*/*.json"))}


def verify():
    old=read(RECORD)
    check(all(old[k]==v for k,v in binding().items()),"execution identity")
    current=earlier()
    check(all(current[k]==v for k,v in old["previous"].items()),"changed old segment")
    new=0
    for name in current.keys()-old["previous"].keys():
        f=ev.DEST/name
        meta=read(f)
        part=f.with_suffix(".npz")
        check(meta["sha256"]==digest(part) and meta["freeze"]==old["freeze"],name)
        check(meta["tag"] in ev.groups(meta["target"]),name)
        with np.load(part,allow_pickle=False) as v:
            check(len(v["cuda"])==meta["n"] and (v["cuda"]==1).all(),name)
        new+=meta["n"]
    return new


def normal_check(target,model,nets,d,pace):
    from base074 import unpack
    a=unpack(cal.path(target,"dev"),dict(target=target,tag="dev"))
    x=d.clean("dev")[a["ids"][:BATCH]]
    ref=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
    result=arrays(GPU.capture(x,model,nets,pace),ref)
    np.testing.assert_array_equal(a["pred"][:BATCH],result["pred"])
    for k in COLUMNS:
        np.testing.assert_allclose(a[k][:BATCH],result[k],atol=1.e-7,rtol=3.e-5,err_msg=k)
    return float(abs(a["z"][:BATCH]-result["z"]).max())


def run():
    if ev.DONE.exists():
        print(ev.complete(),verify())
        return
    spec=binding()
    if not RECORD.exists():
        write(RECORD,dict(**spec,at=stamp(),requested_at=CFG["requested_at"],previous=earlier()))
    b.setup()
    verify()
    d,raw,lock=ev.bind(runtime())
    pace=Pace(d)
    print(stamp(),"GPU-only",lock,torch.cuda.get_device_name(),"temperature",pace.temperature(),flush=True)
    groups={}
    with ev.active_only():
        for t in TARGETS:
            b.setup()
            pace()
            model=Readout(t,classifier(t))
            nets=probes()
            worker=GPU(model,nets)
            err=normal_check(t,model,nets,d,pace)
            print(stamp(),t,"GPU ordinary batch confirmed",err,flush=True)
            groups[t]=ev.full.run_target(t,d,raw,lock,pace,worker)
            del worker,nets,model
            torch.cuda.empty_cache()
    count=verify()
    check(lock==digest(ev.LOCK) and spec==binding(),"binding changed")
    write(ev.DONE,dict(at=stamp(),freeze=lock,groups=groups,scope=spec["scope"],gpu_stage=digest(RECORD),
           gpu_new_observations=count,peak_C=pace.maximum,seconds_cooling=pace.rest,
           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    print(stamp(),"completed",count,ev.complete(),flush=True)


if __name__=="__main__":
    with threadpool_limits(b.R["threads"]):
        run()
