"""Fit the least responsive weight directions on the fixed 17-degree normal partition."""
import sys
import time

import numpy as np
import torch
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from common052 import (P, K, R, D, OUT, ROOT, MODEL, data, old, source, classifier,
                       require, setup, signatures, fingerprint, table)
from response052 import Probe, Pace, capture

BASIS = OUT/"basis.npz"
SOURCE = signatures("fit052.py","response052.py")


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),K["floor"])


def views(z,j):
    """Prediction vs mean, top-two margin, and the direction of predictive cross entropy."""
    i = np.arange(len(z))
    win, runner = np.argsort(-z,kind="stable")[:,:2].T
    v = z.astype(float).copy()
    v[i,win] = -np.inf
    p = np.exp(v-v.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    # The unscaled CE gradient would underflow at near-unit confidence. Its direction
    # is exactly the same up to a global minus sign, which cancels for correlations.
    gap = j[i,win]-j[i,runner]
    grad = j[i,win]-np.einsum("nc,ncd->nd",p,j,dtype=float)
    return j[i,win]-j.mean(1,dtype=float), gap, grad


def centroids(x,y):
    a = unit(x)
    return np.stack([a[y==c].mean(0) for c in range(K["classes"])])


def shuffle(widths):
    rng = np.random.default_rng(K["permutation_seed"])
    bounds = np.cumsum([0,*widths])
    return np.concatenate([rng.permutation(np.arange(a,b)) for a,b in zip(bounds,bounds[1:])])


def fit_one(x,z,y,head=False):
    # The entire tensor of ten raw logit responses constrains the choice of basis.
    dim = x.shape[-1]
    flat = x.reshape(-1,dim).astype(float)
    gram = flat.T@flat/len(flat)
    del flat
    vals, vec = eigh(gram,driver="evd",check_finite=True)
    require(vals[0] >= -vals[-1]*1e-10, "negative response energy")
    np.testing.assert_allclose(vec.T@vec, np.eye(dim), rtol=0,atol=1e-10)
    k = int(K["quiet_fraction"]*dim)
    if head:
        g = gap = ce = x
    else:
        g,gap,ce = views(z,x)
    v = vec[:,:k]
    perm = shuffle([dim] if head else K["channels"])
    diag = np.argsort(gram.diagonal(),kind="stable")
    out = dict(value=vals,basis=vec.astype("f"),perm=perm,diag=diag,mean=centroids(g,y),
               loss=centroids(ce,y),flat_mean=centroids(g@v,y))
    info = dict(dim=dim, directions=k, energy=vals.sum(),
                selected_energy=vals[:k].sum(),trace_fraction=vals[:k].sum()/vals.sum(),
                ratio_uniform=np.sqrt(vals[:k].mean()/vals.mean()),
                ratio_block_shuffle=np.sqrt(vals[:k].mean()/np.sum(v[perm]*(gram@v[perm]))*k),
                min_value=vals[0],median_value=np.median(vals),max_value=vals[-1])
    return out,info


def meta():
    return dict(source=SOURCE, weight=P["weight"], dataset=data.manifest()["dataset_version"],
                manifest=data.P["manifest"], split=data.P["source"])


def load_fit():
    return data.read_pack(BASIS,meta())


def block(params,kind):
    return {k[len(kind)+1:]:v for k,v in params.items() if k.startswith(kind+"_")}


def main():
    setup()
    if BASIS.exists() and BASIS.with_suffix(".json").exists():
        load_fit()
        print("verified existing basis")
        return
    x,y,scene = source("fit")
    net,pace = Probe(classifier()),Pace()
    t = time.perf_counter()
    a = capture(net,x,pace)
    correct = int((a["z"].argmax(1)==y).sum())
    params,rows = {},[]
    for kind in ("kernel","gain","head"):
        fit,summary = fit_one(a.pop(kind),a["z"],y,kind=="head")
        params.update({kind+"_"+name:v for name,v in fit.items()})
        rows.append(dict(kind=kind,**summary))
        print(kind,summary,flush=True)
    table("fit", rows)
    from common import SUP
    cfg,b = data.inventory(MODEL)
    data.store_pack(BASIS,params,dict(meta(),fit_n=len(y),fit_correct=correct,
                    input_sha=fingerprint(x),scene_n=len(set(scene)), labels=fingerprint(y),
                    original_config=data.digest(old.OUT/"inputs.json"),
                    checkpoint=str((ROOT / cfg["checkpoint"]).relative_to(ROOT)),
                    caches=b["cache_sha256"], supplement=data.digest(SUP),
                    context=data.P["context"][MODEL],external=data.P["external_hash"],
                    torch=str(torch.__version__),numpy=np.__version__,python=sys.version,
                    device=torch.cuda.get_device_name(),peak_C=pace.maximum,
                    peak_MiB=torch.cuda.max_memory_allocated()/2**20,elapsed=time.perf_counter()-t))
    print("fitted",correct,len(y), "peak",pace.maximum,flush=True)


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
