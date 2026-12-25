"""One unmodified VGG19 pass per chip. Store scalars and input identities only."""
import sys
import time
from contextlib import contextmanager

import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from base050 import (ROOT, OUT, Q, MODEL, LAYERS, CORE, ROLES, KEYS, data, arrays, require,
                     blocks, tensor, to_numpy, check_data, meta, load, inputs, q8, sources)


@contextmanager
def taps(net):
    bank, hooks = {}, []
    def make_hook(name, shape):
        def read(module, args, value):
            require(list(value.shape[1:]) == shape, name)
            # features[35] uses in-place ReLU. Reduce the preceding tensor immediately.
            bank[name] = value.mean((2,3)) if value.ndim == 4 else value.clone()
        return read
    try:
        for name, spec in Q["targets"].items():
            layer = net.backbone.get_submodule(spec["module"])
            hooks.append(layer.register_forward_hook(make_hook(name, spec["size"])))
        yield bank
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def observe(net, x, pace):
    require(x.dtype == np.float32 and x.min() >= 0 and x.max() <= 1, "input range")
    parts = []
    with taps(net) as bank:
        for sl in blocks(len(x), pace):
            bank.clear()
            z = net(tensor(x[sl]))
            require(bank.keys() == Q["targets"].keys(), "missing activation")
            parts.append(to_numpy(dict(bank, logits=z, pred=z.argmax(1))))
    return arrays(parts)


def whiten(x, factor):
    return solve_triangular(factor, x.T, lower=True, check_finite=False).T


def fit(x, y):
    x = x.astype(float)
    mu, sd = x.mean(0), x.std(0,ddof=1)
    sd[sd <= Q["floor"]] = 1.
    x = (x-mu)/sd
    cats = np.unique(y)
    require(np.array_equal(cats,np.arange(len(cats))) and len(x)>len(cats), "class labels")
    means = np.stack([x[y==k].mean(0) for k in cats])
    res = x-means[y]
    cov = res.T @ res/(len(x)-len(cats))
    cov.flat[::len(sd)+1] += Q["ridge"]
    factor = cholesky(cov,lower=True)
    return dict(mu=mu,sd=sd,chol=factor,centers=whiten(means,factor))


def distance(x, pred, model):
    z = whiten((x-model["mu"])/model["sd"],model["chol"])
    means = model["centers"]
    total = (z*z).sum(1,keepdims=True) - 2*z @ means.T + (means*means).sum(1)
    require(total.min()>-1e-6,"negative distance")
    return total[np.arange(len(z)),pred], total.min(1)


def score(obs, models):
    z, c = obs["logits"].astype(float), obs["pred"]
    out = dict(pred=c, msp=1-softmax(z,axis=1).max(1),
               gap=-np.diff(np.sort(z,axis=1)[:,-2:]).ravel())
    for k, model in models.items():
        out[k], out[k+"_near"] = distance(obs[k],c,model)
    require(all(np.isfinite(out[k]).all() for k in KEYS), "non-finite score")
    return out


def run():
    cfg, binding = check_data()
    pace, net = data.Pace(), data.classifier(MODEL)
    require(not net.training and net.architecture == Q["architecture"], "model architecture")
    start = time.monotonic()
    normal = data.clean("normal")
    require(np.array_equal(q8(normal),normal),"normal precision")
    x, ctx = inputs(Q["fit"],normal)
    obs = observe(net,x,pace)
    require((obs["pre54"] < 0).any() and (obs["relu54"] >= 0).all(), "in-place feature overwrite")
    stats = {k:dict(shape=list(obs[k].shape), constant=int(np.sum(obs[k].astype(float).std(
        axis=0,ddof=1)<=Q["floor"]))) for k in LAYERS}
    models = {k:fit(obs[k],ctx["label"]) for k in LAYERS}
    print("fit",stats,"seconds",round(time.monotonic()-start,1),flush=True)
    del x, obs
    for tag in ROLES:
        save = OUT/"scores"/(tag+".npz")
        if save.is_file() and save.with_suffix(".json").is_file():
            load(tag)
            print("verified",tag,flush=True)
            continue
        stamp = time.monotonic()
        x, ctx = inputs(tag,normal)
        obs = observe(net,x,pace)
        pack = {**ctx, **score(obs,models)}
        if tag in (*CORE,"external"):
            diff = np.sum(pack["pred"] != ctx["pred"])
            require(diff == 0,(tag,"replay mismatches",int(diff)))
        elapsed = time.monotonic()-stamp
        data.store_pack(save,pack,dict(meta(tag),seconds=elapsed,n=len(x),peak_C=pace.maximum))
        print(tag,len(x),round(elapsed,2),"s",pace.maximum,"C",flush=True)
        del pack, obs, x
    splits = {k:dict(n=len(v),scenes=len({s["parent_scene"] for s in v})) for k,v in data.records().items()}
    data.write(OUT/"inputs.json",dict(source=sources(),model=MODEL,checkpoint=str(
        (ROOT/cfg["checkpoint"]).relative_to(ROOT)),sha256=binding["checkpoint_sha256"],
        dataset=data.manifest()["dataset_version"],manifest=data.P["manifest"],
        caches=binding["cache_sha256"],supplement=Q["supplement_sha256"],external=data.P["external_hash"],
        context=data.P["context"][MODEL],fold_seed=data.P["fold_seed"],scenes=data.P["source"],
        parts=splits,layers=stats,torch=str(torch.__version__),numpy=np.__version__,
        python=sys.version,gpu=torch.cuda.get_device_name(),peak_C=pace.maximum,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,tf32=torch.backends.cudnn.allow_tf32))


if __name__ == "__main__":
    torch.set_num_threads(Q["threads"])
    with threadpool_limits(Q["threads"]):
        run()
