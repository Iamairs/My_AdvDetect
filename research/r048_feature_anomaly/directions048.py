"""Tangent second moments fit from normal inputs. Only the training stage needs autograd."""
import torch
import numpy as np

from base048 import OUT, P, config, data, classifier, tensor, blocks, arrays, to_numpy, require, hashes
from path048 import extract
from methods import unit, margin_direction, directional

Q=config("modes.yaml")
SOURCE=hashes("path048.py","path.yaml","directions048.py","modes.yaml")


def collect(net,x,labels,noise):
    x=x.requires_grad_(True)
    obs=extract(net,x)
    v,g,alt=margin_direction(x,obs["logits"],labels)
    parts=[obs[k] for k in Q["features"]]
    joint=torch.cat(parts,dim=1)
    dif=directional(x,joint,dict(decision=v,random=unit(noise)[0]))
    result={"norm":g}
    for key,d in dif.items():
        for k,z in zip(Q["features"],d.split([t.shape[1] for t in parts],dim=1),strict=True):
            result[k+"_"+key]=z
    w=net.backbone.fc.weight
    chain=((w[alt]-w[labels])*result["b_pos_decision"]).sum(1)
    require(torch.allclose(chain,g,atol=1e-5,rtol=1e-5),"margin derivative")
    result["error"]=(chain-g).abs()/g.clamp_min(Q["floor"])
    return to_numpy(result)


def run():
    pace,net=data.Pace(),classifier()
    x,y=data.clean("fit"),data.labels("fit")
    rng=torch.Generator().manual_seed(Q["seed"])
    noise=torch.randn(x.shape,generator=rng)
    with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
        a=arrays([collect(net,tensor(x[s]),tensor(y[s]),noise[s].to(net.input_mean.device))
                  for s in blocks(len(x),pace)])
    data.store_pack(OUT/"derivatives.npz",a,dict(source=SOURCE,peak=pace.maximum))
    print("n",len(x),"zero",int((a["norm"]==0).sum()),"chain error",a["error"].max(),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run()
