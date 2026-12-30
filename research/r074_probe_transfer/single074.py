"""一张图、单个反射网络和两次目标模型前向。需要显式说明阈值从哪一折取得。"""
import argparse
import json
from pathlib import Path

import torch

from base074 import (ROOT, DEV, TR, TARGETS, SEEDS, S, Readout, classifier, load_probe,
                     check, b, op, read, digest, path_for, MstarClassifier)
from cpu074 import low_priority
from scoring074 import ALIAS, PROBES
import calibrate074 as cal
from detect071 import read_chip

NAMES = {v:k for k,v in ALIAS.items()}


def conditional(x, delta, pred, models, key):
    root = models["stats"]["score"]
    d = (x.double() @ models["basis"] - root["mean"][pred]) / root["rms"]
    score = ((d @ root["inv"]) * d).sum(1)
    section = models["stats"][key+"_score"]
    response = section["response"]
    u = (delta.double() - response["mean"][pred]) / response["rms"]
    residual = u - d @ section["beta"]
    extra = ((residual @ section["inv"])*residual).sum(1)
    return score,extra


class Detector:
    def __init__(self, target, probe, calibration, rule="fixed", seed=SEEDS[0], device="cpu"):
        check(target in TARGETS and probe in NAMES, "model")
        check(calibration in ("pilot","1","2","source") and rule in ("fixed","strict"), "threshold")
        check(seed in SEEDS, "seed")
        check(device in ("cpu",DEV),"device")
        self.device=device
        b.setup(seed)
        self.name=NAMES[probe]+("" if seed==SEEDS[0] or probe=="fixed" else "2")
        check(self.name in PROBES,"probe")
        # 单图不读评价缓存、配对图或正常参考图。只检查相应的拟合统计量与锁。
        meta=read(cal.LOCK)
        record=cal.DEST/target/"thresholds.json"
        check(meta["targets"][target]==digest(record),"threshold file")
        cfg=read(record)
        check(cfg["recipe"]==cal.recipe(), "scoring version")
        self.t=cfg["limits"][calibration][rule]
        p=record.parent/"fit.pt"
        check(cfg["artifacts"]["fit.pt"]==digest(p),"target stats")
        self.stats=torch.load(p,map_location=device,weights_only=True)
        if device=="cpu":
            low_priority()
            cf=TARGETS[target]
            ck=ROOT/cf["checkpoint"]
            check(digest(ck)==cf["sha"],target)
            model=MstarClassifier(torch.load(ck,map_location=device,weights_only=True))
            check(model.classes==b.INFO["classes"] and model.architecture==cf["architecture"],target)
            self.net=Readout(target,model.eval().requires_grad_(False))
            self.probe=None
            if probe!="fixed":
                path=path_for(seed,probe)
                sha=TR["archived"][seed] if probe=="resnet18" else read(path.with_suffix(".json"))["sha"]
                check(digest(path)==sha,"probe version")
                self.probe=op.BlindCentre().eval().requires_grad_(False)
                self.probe.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        else:
            self.net=Readout(target,classifier(target))
            self.probe=load_probe(seed,probe)

    def score(self,x):
        check(x.dtype==torch.float32 and x.ndim==4 and x.shape[1:]==(1,128,128), "input")
        x1=op.mirror(x,self.probe,parity=S["parity"])
        f,z=self.net(x)
        last,z1=self.net(x1)
        delta=last-f
        a,r=conditional(z,delta,z.argmax(1),self.stats,self.name)
        return dict(response=delta.square().mean(1),joint=a+r,state=a,residual=r,
                    pred=z.argmax(1),after=z1.argmax(1))

    @torch.inference_mode()
    def __call__(self, image):
        b.validate(image)
        check(len(image)==1,"single chip")
        out=self.score(torch.from_numpy(image.copy()).to(self.device))
        result=dict(prediction=b.INFO["classes"][int(out["pred"][0])],
                    after=b.INFO["classes"][int(out["after"][0])],
                    state=float(out["state"][0]),residual=float(out["residual"][0]))
        for k in S["primary"]:
            t=self.t[self.name+"_"+k]
            s=float(out[k][0])
            result[k]=dict(score=s,threshold=t,alarm=s>t)
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("chip",type=Path)
    p.add_argument("--target",choices=TARGETS,default="vgg19")
    p.add_argument("--probe",choices=NAMES,default="resnet18")
    p.add_argument("--calibration",choices=["pilot","1","2","source"],required=True,
                   help="校准来源。评价第 1 折用 2，评价第 2 折用 1。pilot 为预检的 324 张，source 为 17°。")
    p.add_argument("--rule",choices=["fixed","strict"],default="fixed")
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument("--device",choices=["cpu",DEV],default="cpu")
    args=p.parse_args()
    run=Detector(args.target,args.probe,args.calibration,args.rule,args.seed,args.device)
    record=run(read_chip(ROOT/args.chip))
    print(json.dumps(dict(target=args.target,training=args.probe,calibration=args.calibration,
                          rule=args.rule,seed=args.seed,device=args.device,**record),ensure_ascii=False,indent=2))
