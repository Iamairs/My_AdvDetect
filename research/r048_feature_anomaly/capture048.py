"""Extract independent static, even-response and first-pool scores from one input."""
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F

from base048 import (P,OUT,PROBE,DEV,TAGS,MODEL,data,require,hashes,blocks,inputs,
                     classifier,tensor,trunk,tail,to_numpy,arrays,validate_capture)
from geometry048 import (fit_geometry,static_scores,md,gaussian,unit,magnitude,
                      flatten,submodel)

VECTORS=["even","odd","first","pool","pool_even"]
SOURCE=hashes("geometry048.py","capture048.py")


def signs():
    rng=torch.Generator().manual_seed(PROBE["seed"])
    return (torch.randint(0,2,(PROBE["pairs"],1,1,128,128),generator=rng)*2-1).float().to(DEV)


def top_gap(z,pooled):
    # Zeros outside the frame are no larger than post-ReLU samples.
    pad=F.pad(z,(1,1,1,1))
    h,w=pooled.shape[-2:]
    first,second=torch.zeros_like(pooled),torch.zeros_like(pooled)
    for i in range(3):
        for j in range(3):
            v=pad[:,:,i:i+2*h:2,j:j+2*w:2]
            second=torch.maximum(second,torch.minimum(first,v))
            first=torch.maximum(first,v)
    return pooled-second


def noise_pair(x,u):
    delta=torch.minimum(x,1-x).clamp_max(PROBE["amp_255"]/255)*u
    return x+delta,x-delta


def fixed_drop(z,z_other):
    idx=z.topk(2,dim=1).indices
    m=(z-z_other).gather(1,idx)
    return m[:,0]-m[:,1]


def batch(net,x,patterns):
    b=net.backbone
    a=trunk(net,x)
    pool=b.maxpool(a)
    h,z,f=tail(net,pool)
    delta=top_gap(a,pool)*PROBE["gap_fraction"]
    lower,zlow,_=tail(net,pool-delta)
    higher,_,_=tail(net,pool+delta)
    out=dict(h=h,spatial=f,logits=z,pred=z.argmax(1),pool=lower-h,
             pool_even=(lower+higher)*.5-h,pool_input=delta.flatten(1).norm(dim=1),
             pool_logits=(z-zlow).norm(dim=1),pool_margin=fixed_drop(z,zlow))
    plus,minus=[],[]
    for u in patterns:
        x1,x2=noise_pair(x,u)
        for arr,img in ((plus,x1),(minus,x2)):
            arr.append(tail(net,b.maxpool(trunk(net,img)))[0])
    p,q=torch.stack(plus),torch.stack(minus)
    even=(p+q).mean(0)*.5-h
    odd=(p-q).mean(0)*.5
    zmid=b.fc(h+even)
    typical=((p-q)*.5).square().sum(2).mean(0).sqrt()
    out.update(even=even,odd=odd,first=p.mean(0)-h,
               even_logits=(z-zmid).norm(dim=1),even_margin=fixed_drop(z,zmid),
               even_ratio=even.norm(dim=1)/typical.clamp_min(PROBE["floor"]))
    return out


@torch.inference_mode()
def extract(net,x,patterns,pace):
    return arrays([to_numpy(batch(net,tensor(x[sl]),patterns)) for sl in blocks(len(x),pace)])


def fit(net,obs,y):
    static=fit_geometry(obs,y,net.backbone.fc.weight.detach().cpu().numpy())
    d={k:gaussian(obs[k],y) for k in VECTORS}
    d.update(static=static,unit=gaussian(unit(obs["h"].astype(float)),y))
    return flatten(d)


def score(obs,models):
    s=static_scores(obs,submodel(models,"static"))
    s["unit_md"]=md(unit(obs["h"].astype(float)),submodel(models,"unit"))
    for key in VECTORS:
        s[key+"_md"]=md(obs[key],submodel(models,key))
        s[key+"_l2"]=magnitude(obs[key])
    for k in ("pool_input","pool_logits","pool_margin","even_logits","even_margin","even_ratio","pred"):
        s[k]=obs[k]
    missing={k for keys in P["first"].values() for k in keys if k not in s}
    require(not missing,("missing scores",missing))
    return s


def metadata(tag):
    return dict(source=SOURCE,tag=tag,model=MODEL,parameters=data.digest(OUT/"fit.npz"))


def get(tag):
    return data.read_pack(OUT/"scores"/(tag+".npz"),metadata(tag))


def run(tags):
    net,pace=classifier(),data.Pace()
    patterns=signs()
    path=OUT/"fit.npz"
    if not path.is_file() or data.read(path.with_suffix(".json"))["source"]!=SOURCE:
        x,ctx=inputs("fit",None)
        obs=extract(net,x,patterns,pace)
        models=fit(net,obs,ctx["label"])
        data.store_pack(path,models,dict(source=SOURCE,model=MODEL,fit=len(x)))
        print("fitted",len(x),pace.maximum,flush=True)
        del obs,x
    models=data.read_pack(path,dict(source=SOURCE,model=MODEL))
    normal=data.clean("normal")
    for tag in tags:
        path=OUT/"scores"/(tag+".npz")
        if path.is_file():
            get(tag)
            continue
        start=time.monotonic()
        x,ctx=inputs(tag,normal)
        obs=extract(net,x,patterns,pace)
        pack=validate_capture(tag,ctx,score(obs,models))
        data.store_pack(path,pack,dict(metadata(tag),seconds=time.monotonic()-start,peak=pace.maximum))
        print(tag,len(x),round(time.monotonic()-start,2),pace.maximum,flush=True)
        del x,obs


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tags",nargs="*",default=["normal",*TAGS])
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.tags)
