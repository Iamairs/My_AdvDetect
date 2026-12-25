"""Observe the two parts of ResNet's last preactivations without changing its outputs."""
import argparse
import time
import numpy as np
import torch
from base048 import (OUT,MODEL,DEV,P,TAGS,config,data,require,classifier,tensor,blocks,
                     inputs,hashes,to_numpy,arrays,trunk)

Q=config("path.yaml")
SOURCE=hashes("path048.py","path.yaml")


def split_block(block,x):
    residual=block.bn2(block.conv2(block.relu(block.bn1(block.conv1(x)))))
    skip=x if block.downsample is None else block.downsample(x)
    z=residual+skip
    pos=z.relu()
    pairs=dict(pos=pos,neg=(-z).relu(),raw=z,mean_abs=z.abs(),rate=(z>0).to(z),
               residual=residual,skip=skip)
    means={k:v.mean((2,3)) for k,v in pairs.items()}
    means.update(std=pos.std((2,3),unbiased=False))
    return pos,means


def extract(net,x):
    b=net.backbone
    f=b.maxpool(trunk(net,x))
    out={}
    for j in Q["stages"]:
        f=getattr(b,"layer"+str(j))(f)
        out["stage"+str(j)]=f.mean((2,3))
    for key,block in zip(Q["blocks"],b.layer4,strict=True):
        f,signals=split_block(block,f)
        out.update({key+"_"+k:v for k,v in signals.items()})
    out["b_sqrt"]=f.pow(Q["gamma"]).mean((2,3))
    out["b_sq"]=f.square().mean((2,3))
    out["logits"]=b.fc(b.avgpool(f).flatten(1))
    out["pred"]=out["logits"].argmax(1)
    return out


def file(tag,mode):
    return OUT/("path_"+mode)/(tag+".npz")


def load(tag,mode="pilot"):
    return data.read_pack(file(tag,mode),dict(source=SOURCE,model=MODEL,tag=tag,mode=mode))


@torch.inference_mode()
def run(tags,mode):
    net,pace=classifier(),data.Pace()
    normal=data.clean("normal")
    for tag in tags:
        save=file(tag,mode)
        if save.is_file():
            load(tag,mode)
            continue
        start=time.monotonic()
        x,ctx=inputs(tag,normal)
        if mode=="pilot" and "fold" in ctx:
            i=np.flatnonzero(ctx["fold"]==P["pilot_fold"])
            x=x[i]
            ctx={k:v[i] for k,v in ctx.items()}
        obs=arrays([to_numpy(extract(net,tensor(x[s]))) for s in blocks(len(x),pace)])
        diff=int((ctx["pred"]!=obs["pred"]).sum()) if "pred" in ctx else 0
        if tag in ("normal","external",*TAGS):
            require(diff==0,(tag,diff))
        if mode!="pilot":
            raise ValueError("only generate the exploratory activations here")
        pack={**{k:v for k,v in ctx.items() if k!="pred"},**obs}
        data.store_pack(save,pack,dict(source=SOURCE,model=MODEL,tag=tag,mode=mode,
                                      peak=pace.maximum,seconds=time.monotonic()-start))
        print(tag,len(x),diff,round(time.monotonic()-start,2),pace.maximum,flush=True)
        del x,obs,pack


if __name__=="__main__":
    torch.set_num_threads(2)
    run(["fit","normal",*TAGS],"pilot")
