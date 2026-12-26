"""Single-chip replacement of either final factor by its clean expectation, not a reconstructed image."""
import argparse
import time

import numpy as np
from scipy.linalg import eigh
import torch
from threadpoolctl import threadpool_limits
import yaml

from common053 import (HERE,TAGS,P,K,OUT,M,R,DEV,Dataset,data,prev,source,read,require,setup,fingerprint,identity,
                       Probe,Pace,classifier)
from factors053 import observe
from observe053 import load as previous, ORDER

L=yaml.safe_load((HERE/"late.yaml").read_text("utf-8"))
DIRECT=L["activation"]+L["pre_relu"]
TYPES=L["factors"]+DIRECT
FILES=("late.yaml","late053.py","factors053.py")
DEST=OUT/"late"
BASE=DEST/"normal_model.npz"


class Last:
    def __init__(self,probe):
        n=len(L["layers"])
        require(K["layers"][-n:]==L["layers"] and n==2,"last two")
        self.net=probe.net
        self.layers=probe.layers[-n:]
        self.basis=probe.basis[-n:]


@torch.enable_grad()
def components(last,x):
    """A spatial tensor at conv2 per direction and one adjoint field per logit."""
    masks={}
    hooks=[]
    def save(index):
        def receive(mod,args):
            # BasicBlock uses its ReLU twice. The second call is the sum before ReLU.
            masks[index]=args[0].detach().clone()
        return receive
    try:
        for k,block in zip(("a","b"),last.net.backbone.layer4,strict=True):
            hooks.append(block.relu.register_forward_pre_hook(save(k)))
        z,feat,states=observe(last,x)
    finally:
        for hook in hooks:
            hook.remove()
    u=torch.cat(feat,dim=1).flatten(2)
    rows=[]
    for i in range(z.shape[1]):
        g=torch.autograd.grad(z[:,i].sum(),states,retain_graph=i+1<z.shape[1])
        rows.append(torch.cat(g,dim=1).flatten(2))
    d=torch.stack(rows,1)
    direct={}
    for k,m in masks.items():
        direct[k+"_gate"]=(m>0).float().mean((2,3))
        direct[k+"_raw"]=m.mean((2,3))
    return z.detach(),u,d,direct


def contract(f,g):
    return (g*f.unsqueeze(1)).sum(3)


def parts(f,g,mu,nu):
    x=contract(f,g)
    a=contract(f,nu)
    b=contract(mu,g)
    ab=contract(f-mu,g-nu)
    return dict(joint=x,forward=a,backward=b,interaction=ab)


def batches(x,pace):
    for start in range(0,len(x),L["cell_batch"]):
        sl=slice(start,min(len(x),start+L["cell_batch"]))
        pace()
        yield sl,torch.as_tensor(x[sl],device=DEV)


def put(values):
    return {k:v.detach().cpu().numpy() for k,v in values.items()}


def model_meta():
    return dict(identity(*FILES),source_n=prev.P["source"]["fit"])


def low(gram):
    w,v=eigh(gram,driver="evd")
    require(w.min()>=-abs(w.max())*1.e-9,"PSD")
    k=int(len(w)*L["quiet_fraction"])
    require(0<k<len(w),"rank")
    return v[:,:k].astype("f"),float(w[:k].sum()/w.sum())


def train(last,pace):
    x,_,scene=source("fit")
    meta=dict(model_meta(),inputs=fingerprint(x),scenes=len(set(scene)))
    if BASE.is_file() and BASE.with_suffix(".json").is_file():
        return data.read_pack(BASE,meta)
    tic=time.perf_counter()
    # Compute expectation for each coordinate and spatial location, not by angle or class.
    total_f,total_g=0.,0.
    for sl,v in batches(x,pace):
        _,u,d,_=components(last,v)
        total_f=total_f+u.double().sum(0,keepdim=True)
        total_g=total_g+d.double().sum(0,keepdim=True)
    mu,nu=(total_f/len(x)).float(),(total_g/len(x)).float()
    print("normal factor means",mu.shape,nu.shape,pace.maximum,flush=True)
    # Accumulate blockwise Grams in double precision. No test observations take part.
    grams={}
    chunk={k:[] for k in TYPES}
    direct_train={}
    for sl,v in batches(x,pace):
        z,u,d,feat=components(last,v)
        factors=parts(u,d,mu,nu)
        for key,a in put({**factors,**feat}).items():
            chunk[key].append(a)
            if key in DIRECT:
                if key not in direct_train:
                    direct_train[key]=np.empty((len(x),a.shape[1]),dtype=np.float32)
                direct_train[key][sl]=a
        if sl.stop%L["fit_blocks"]==0 or sl.stop==len(x):
            for key,items in chunk.items():
                a=np.concatenate(items).reshape(-1,items[0].shape[-1]).astype(float)
                grams[key]=grams.get(key,0.)+a.T@a
                items.clear()
            if sl.stop%(L["fit_blocks"]*3)==0 or sl.stop==len(x):
                print("normal grams",sl.stop,len(x),pace.maximum,flush=True)
    result=put(dict(mu=mu,nu=nu))
    energies={}
    for key,gram in grams.items():
        result[key],energies[key]=low(gram)
    result.update({"fit_"+k:v for k,v in direct_train.items()})
    data.store_pack(BASE,result,dict(meta,energies=energies,seconds=time.perf_counter()-tic,peak_C=pace.maximum))
    print("fit energy",energies,flush=True)
    return result


def meta(split,t):
    return dict(identity(*FILES),split=split,tag=t,normal=data.digest(BASE))


def path(split,t):
    return DEST/split/(t+".npz")


def load(split,t="normal"):
    return data.read_pack(path(split,t),meta(split,t))


def score(x,last,model,pace):
    mu,nu=[torch.as_tensor(model[k],device=DEV) for k in ("mu","nu")]
    params={k:torch.as_tensor(model[k],device=DEV) for k in TYPES}
    result={}
    for sl,v in batches(x,pace):
        z,u,d,feat=components(last,v)
        factors=parts(u,d,mu,nu)
        scores=dict(z=z,**feat)
        for key,val in {**factors,**feat}.items():
            m=val.reshape(len(val),-1,val.shape[-1])
            total=(m*m).sum((1,2))
            proj=(m@params[key]).square().sum((1,2))
            scores[key+"_low"]=proj
            scores[key+"_total"]=total
            scores[key+"_share"]=proj/total.clamp_min(M["floor"])
        for k,a in put(scores).items():
            if k not in result:
                result[k]=np.empty((len(x),*a.shape[1:]),dtype=a.dtype)
            result[k][sl]=a
    require(all(np.isfinite(v).all() for v in result.values()),"nonfinite score")
    return result


def run(stages):
    setup()
    last,pace=Last(Probe(classifier())),Pace()
    model=train(last,pace)
    for split in stages:
        if split=="fit":
            continue
        dataset=Dataset(split) if split!="dev" else None
        roles={"screen":ORDER,"held":P["ordinary"]+list(TAGS)}
        for t in roles.get(split,["normal"]):
            f=path(split,t)
            x=source(split)[0] if split=="dev" else dataset.get(t)[0]
            md=dict(meta(split,t),images=fingerprint(x))
            if f.is_file() and f.with_suffix(".json").is_file():
                data.read_pack(f,md)
                continue
            tick=time.perf_counter()
            a=score(x,last,model,pace)
            ref=read(split,t)
            np.testing.assert_array_equal(a["z"].argmax(1),ref["pred"])
            if split in ("screen","calibration"):
                old=previous(split,t)
                expected=np.sum(old["j"][:,:,-sum(K["channels"][-2:]):].astype(float)**2,axis=(1,2))
                np.testing.assert_allclose(a["joint_total"],expected,rtol=3e-6)
                np.testing.assert_allclose(a["z"],old["z"],rtol=1e-6,atol=1e-6)
            data.store_pack(f,a,dict(md,n=len(x),seconds=time.perf_counter()-tick,peak_C=pace.maximum))
            print("late",split,t,len(x),pace.maximum,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stages",nargs="+",choices=["fit","dev","calibration","screen","held"])
    args=ap.parse_args()
    with threadpool_limits(R["cpu_threads"]):
        run(args.stages)
