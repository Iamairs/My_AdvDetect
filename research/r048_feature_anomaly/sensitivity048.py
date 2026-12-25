"""First derivative of normal feature energy at the observed input, never image recovery."""
import argparse
import numpy as np
import torch
import time
from base048 import (P,OUT,DEV,MODEL,TAGS,config,hashes,blocks,to_numpy,arrays,
                     inputs,data,require,classifier,tensor,tail,trunk)
from geometry048 import submodel
from capture048 import SOURCE as INITIAL
from pilot import pilot

Q=config("sensitivity.yaml")
SOURCE=hashes("sensitivity048.py","sensitivity.yaml","geometry048.py")
F=Q["floor"]


def prepare():
    d=data.read_pack(OUT/"fit.npz",dict(source=INITIAL,model=MODEL))
    return {k:tensor(v) for k,v in submodel(d,"static").items()}


def length(x):
    return x.flatten(1).norm(dim=1)


def cosine(g,d):
    return (g*d).flatten(1).sum(1)/(length(g)*length(d)).clamp_min(F)


def energies(h,params):
    f=(h.double()-params["mu"])/params["sd"]
    diff=f[:,None]-params["means"]
    return ((diff@params["prec"])*diff).sum(-1)


def sensitivity(net,x,params):
    x=x.requires_grad_(True)
    h,z,_=tail(net,net.backbone.maxpool(trunk(net,x)))
    d=energies(h,params)
    vals,classes=z.topk(2,dim=1)
    pred=classes[:,0]
    chosen=d.min(1).values
    predicted=d.gather(1,pred[:,None]).flatten()
    targets=[chosen*.5,predicted*.5,vals[:,0]-vals[:,1],vals[:,0]-z.mean(1)]
    g,gp,m,l=[torch.autograd.grad(t.sum(),x,retain_graph=i+1<len(targets))[0].detach()
              for i,t in enumerate(targets)]
    with torch.no_grad():
        grad=length(g)
        slope=grad/chosen.sqrt().clamp_min(F)
        c=cosine(g,m)
        radius=h.norm(dim=1)
        return dict(md=chosen,pred=pred,force=grad,slope=slope,md_pred=predicted,
                    force_pred=length(gp),susceptibility=grad*c.abs(),decision_share=c.abs(),
                    grad_margin=length(m),grad_logit=length(l),force_l1=g.flatten(1).abs().sum(1),
                    confidence_cos=cosine(g,l).abs(),force_max=g.flatten(1).abs().amax(1),
                    radius=radius,radius_lo=-radius,force_lo=-grad,slope_lo=-slope)


def portion(x,ctx,part):
    if part=="full" or "fold" not in ctx:
        return x,ctx
    ix=np.flatnonzero(ctx["fold"]==P["pilot_fold"])
    return x[ix],{k:v[ix] for k,v in ctx.items()}


def path(tag,part):
    return OUT/("sensitivity_"+part)/(tag+".npz")


def meta(tag,part):
    return dict(source=SOURCE,geometry=data.digest(OUT/"fit.npz"),tag=tag,part=part)


def get(tag,part="pilot"):
    return data.read_pack(path(tag,part),meta(tag,part))


def run(tags,part):
    net,params,pace=classifier(),prepare(),data.Pace()
    normal=data.clean("normal")
    for tag in tags:
        if path(tag,part).is_file():
            get(tag,part)
            continue
        start=time.monotonic()
        images,ctx=portion(*inputs(tag,normal),part)
        obs=arrays([to_numpy(sensitivity(net,tensor(images[s]),params)) for s in blocks(len(images),pace)])
        diff=int((ctx["pred"]!=obs["pred"]).sum()) if "pred" in ctx else 0
        if tag in ("normal","external",*TAGS) and part=="full":
            require(diff==0,tag)
        pack={**{k:a for k,a in ctx.items() if k!="pred"},**obs}
        data.store_pack(path(tag,part),pack,dict(meta(tag,part),pred_diff=diff,peak=pace.maximum))
        print(tag,len(images),"diff",diff,"max C",pace.maximum,round(time.monotonic()-start,1),flush=True)
        del images
    if part=="pilot":
        pilot(get,Q["primary"]+Q["compare"],name="pilot_sensitivity")


if __name__=="__main__":
    torch.set_num_threads(2)
    cli=argparse.ArgumentParser()
    cli.add_argument("--part",choices=["pilot","full"],default="pilot")
    cli.add_argument("tags",nargs="*",default=["normal",*TAGS])
    opts=cli.parse_args()
    run(opts.tags,opts.part)
