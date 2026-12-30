"""温控暂停过长时改用两个低优先级 CPU 线程。每批图的所有比较均用同一设备。"""
import ctypes
import time

import numpy as np
import torch
import yaml

from base074 import (HERE, ROOT, S, OUT, DEV, TARGETS, b, classifier, Readout, check, stamp,
                     signatures, read, write, digest, paced)
import cpu074 as cpu
import evaluate074 as ev
import calibrate074 as cal
from scoring074 import probes, vectors

CFG=yaml.safe_load((HERE/"device.yaml").read_text(encoding="utf-8"))


def runtime():
    return signatures("cpu074.py","compute.yaml","run074.py","device.yaml")


class Switch(Exception):
    pass


class Pace:
    def __init__(self,d):
        self.monitor=d.Pace()
        self.last=self.rest=self.maximum=self.gpu_peak=0
        self.clock=0
        self.active=False

    def temperature(self):
        if self.monitor.api is None:
            return 0
        value=ctypes.c_uint()
        check(self.monitor.api.nvmlDeviceGetTemperature(self.monitor.gpu,0,ctypes.byref(value))==0,"NVML")
        self.maximum=max(self.maximum,value.value)
        return value.value

    def go(self):
        self.clock=time.monotonic()
        value=self.temperature()
        if value>cpu.C["gpu_limit"] and not self.active:
            return False
        return self.monitor.api is not None and torch.cuda.is_available()

    def __call__(self):
        if time.monotonic()-self.last < b.RUN["thermal"]["interval"]:
            return
        while True:
            self.last=time.monotonic()
            temp=self.temperature()
            self.gpu_peak=max(temp,self.gpu_peak)
            if temp<=cpu.C["gpu_limit"]:
                self.active=True
                return
            if self.last-self.clock>=CFG["gpu_wait_seconds"]:
                self.active=False
                raise Switch()
            time.sleep(CFG["gpu_pause_seconds"])
            self.rest+=time.monotonic()-self.last

    def check_cpu(self):
        if self.temperature() < CFG["cpu_pause_temperature"]:
            return
        while self.temperature()>CFG["cpu_resume_temperature"]:
            time.sleep(CFG["cpu_pause_seconds"])
            self.rest+=CFG["cpu_pause_seconds"]


class Execution:
    def __init__(self,target,pace):
        self.target=target
        self.cpu=cpu.cpu_models(target)
        self.gpu=None
        self.pace=pace
        self.cpu_count=self.gpu_count=0

    @torch.inference_mode()
    def step(self,x,raw=False):
        p=self.pace
        if p.go():
            try:
                with paced(p):
                    if self.gpu is None:
                        self.gpu=Readout(self.target,classifier(self.target)), probes()
                        p()
                    reader,nets=self.gpu
                    a=x.to(DEV)
                    if raw:
                        values={"pred":reader.net(a).argmax(1)}
                    else:
                        values=vectors(a,reader,nets,p)
                    values={k:t.cpu() for k,t in values.items()}
                self.gpu_count+=1
                return values,1
            except Switch:
                print(stamp(),"cooling, retry entire batch on CPU",flush=True)
        p.check_cpu()
        reader,nets=self.cpu
        values={"pred":reader.net(x).argmax(1)} if raw else vectors(x,reader,nets)
        self.cpu_count+=1
        return values,0

    def classify(self, net, x, pace):
        cpu.low_priority()
        return np.concatenate([self.step(a,True)[0]["pred"][:n].numpy() for a,n in cpu.batches(x)])

    def capture(self,x,reader,nets,pace):
        cpu.low_priority()
        parts=[]
        for a,n in cpu.batches(x):
            row,device=self.step(a)
            row["cuda"]=torch.full((len(a),),device,dtype=torch.int8)
            parts.append({k:v[:n].clone() for k,v in row.items()})
        return {k:torch.cat([r[k] for r in parts]) for k in parts[0]}


def main():
    if ev.DONE.exists():
        print(ev.complete())
        return
    cpu.low_priority()
    d,raw,freeze=ev.bind(runtime())
    pace=Pace(d)
    records={}
    print(stamp(),"evaluation locked",freeze,"ambient",pace.temperature(),flush=True)
    for target in TARGETS:
        execution=Execution(target,pace)
        reader,nets=execution.cpu
        stats=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
        pace.check_cpu()
        check_stats=cpu.parity(reader,nets,stats,d)
        print(stamp(),target,"normal CPU check",check_stats,flush=True)
        records[target]=ev.run_target(target,d,raw,freeze,pace,execution)
        print(stamp(),target,"new CPU and GPU batches",execution.cpu_count,execution.gpu_count,flush=True)
        del execution,nets,reader,stats
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    lock=read(ev.LOCK)
    check(freeze==digest(ev.LOCK) and lock["runtime"]==runtime()
          and lock["code"]==signatures("evaluate074.py"),"runtime changed")
    write(ev.DONE,dict(at=stamp(),freeze=freeze,groups=records,peak_C=pace.maximum,
                       active_gpu_peak=pace.gpu_peak,seconds_cooling=pace.rest))
    print(stamp(),"complete",ev.complete(),flush=True)


if __name__=="__main__":
    main()
