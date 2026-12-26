"""Split each convolution weight derivative into spatial inputs and downstream derivatives."""
from contextlib import contextmanager
import time

import numpy as np
import torch
from torch.nn import functional as nnf

from common053 import K, R, require


@contextmanager
def tap(probe, packets):
    handles=[]
    def hook(index):
        def receive(mod, args, out):
            # First conv2 is a leaf. Subsequent layers must keep their original graph.
            if not out.requires_grad:
                out.requires_grad_(True)
            with torch.no_grad():
                feat=nnf.conv2d(args[0],probe.basis[index],None,mod.stride,mod.padding,
                               mod.dilation,mod.groups)
            packets.append((index,feat,out))
        return receive
    try:
        for i,m in enumerate(probe.layers):
            handles.append(m.register_forward_hook(hook(i)))
        yield
    finally:
        for h in handles:
            h.remove()


def observe(probe,x):
    packet=[]
    with tap(probe,packet):
        z=probe.net(x)
    require([a[0] for a in packet]==list(range(len(probe.layers))),"layer order")
    return z,[a[1] for a in packet],[a[2] for a in packet]


def dot_spatial(fields,grads):
    return torch.cat([(u*v).flatten(2).sum(2) for u,v in zip(fields,grads,strict=True)],dim=1)


@torch.enable_grad()
def factored(probe,images):
    """J[i,j] uses features from image i, output gradient from image j, without changing weights."""
    obs=[observe(probe,x) for x in images]
    n=len(images[0])
    z=torch.stack([v[0].detach() for v in obs])
    jac=[]
    norms=[]
    for score,_,out in obs:
        rows=[]
        by_class=[]
        for c in range(score.shape[1]):
            g=torch.autograd.grad(score[:,c].sum(),out,retain_graph=c+1<score.shape[1])
            rows.append(torch.stack([dot_spatial(feat,g) for _,feat,_ in obs]))
            by_class.append(torch.stack([(v*v).flatten(1).sum(1) for v in g],dim=1))
        jac.append(torch.stack(rows,2))
        norms.append(torch.stack(by_class,1))
    j=torch.stack(jac,1)
    require(j.shape[:4]==(len(obs),len(obs),n,z.shape[2]),"jacobian")
    return z,j,torch.stack(norms)


def capture(probe,batches,pace):
    started=time.perf_counter()
    device=next(probe.net.parameters()).device
    n=len(batches[0])
    b=R["batch"]
    require(all(x.shape==batches[0].shape for x in batches),"paired sizes")
    packs=[]
    for start in range(0,n,b):
        sl=slice(start,min(start+b,n))
        pace()
        v=[torch.as_tensor(x[sl],device=device) for x in batches]
        z,j,norm=factored(probe,v)
        packs.append((z.cpu().numpy(),j.cpu().numpy(),norm.cpu().numpy()))
        del v,z,j,norm
    result=[np.concatenate([p[k] for p in packs],axis=axis) for k,axis in enumerate((1,2,1))]
    require(all(np.isfinite(x).all() for x in result),"response finite")
    print("factored",n,len(batches),"time",round(time.perf_counter()-started,2),
          "peak",pace.maximum,flush=True)
    return result


def measure(j,v):
    j=j.astype(float)
    total=np.einsum("ncd,ncd->n",j,j)
    p=j@v
    selected=np.einsum("nck,nck->n",p,p)
    require((total>0).all() and (selected>0).all(),"vanishing response")
    return dict(total=total,selected=selected,share=selected/total)


def split_log(x):
    """Symmetric two-factor decomposition, retaining the interaction for interpretation."""
    l=np.log(x)
    f=((l[1,0]-l[0,0])+(l[1,1]-l[0,1]))*.5
    g=((l[0,1]-l[0,0])+(l[1,1]-l[1,0]))*.5
    delta=l[1,1]-l[0,0]
    np.testing.assert_allclose(f+g,delta,rtol=1e-10,atol=1e-12)
    return dict(forward=f,downstream=g,delta=delta,
                interaction=l[1,1]+l[0,0]-l[1,0]-l[0,1])


def layer_log_change(a,b,v,widths):
    """Attribute change in log projection share. Split symmetric cross terms evenly."""
    def unit(x):
        y=x.astype(float)
        return y/np.linalg.norm(y,axis=(1,2),keepdims=True)
    u,w=unit(a),unit(b)
    p,q=u@v,w@v
    s=np.einsum("ncd,ncd->n",p,p)
    t=np.einsum("ncd,ncd->n",q,q)
    scale=np.divide(np.log(t)-np.log(s),t-s,out=2/(s+t),where=np.abs(t-s)>1e-8*(s+t))
    effect=np.einsum("ncd,ncd->nd",w-u,(p+q)@v.T)
    bounds=np.cumsum([0,*widths])
    require(effect.shape[1]==bounds[-1],"layer dimensions")
    by=np.add.reduceat(effect,bounds[:-1],axis=1)*scale[:,None]
    np.testing.assert_allclose(by.sum(1),np.log(t)-np.log(s),rtol=1e-8,atol=1e-10)
    return by


def dissect(j,v,widths):
    v=v.astype(float)
    n=j.shape[2]
    triples=[measure(part,v) for part in j.reshape(-1,n,*j.shape[-2:])]
    out={}
    for k in ("total","selected","share"):
        x=np.stack([p[k] for p in triples]).reshape(2,2,n)
        out[k]=x
        for term,value in split_log(x).items():
            out[k+"_"+term]=value
    for term in ("forward","downstream","delta","interaction"):
        np.testing.assert_allclose(out["selected_"+term]-out["total_"+term],out["share_"+term],
                                   atol=1e-10)
    def path(i,k):
        return layer_log_change(j[i],j[k],v,widths)
    out["layer_forward"]=(path((0,0),(1,0))+path((0,1),(1,1)))*.5
    out["layer_downstream"]=(path((0,0),(0,1))+path((1,0),(1,1)))*.5
    out["layer_delta"]=out["layer_forward"]+out["layer_downstream"]
    for term in ("forward","downstream","delta"):
        np.testing.assert_allclose(out["layer_"+term].sum(1),out["share_"+term],atol=1e-9)
    return out
