"""Manual VGG19 replay, dense cross-check and exact class distance on the classifier's native grid."""
import time

import numpy as np
import torch
import yaml
from scipy.linalg import cholesky,solve_triangular
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from base050 import (Q, OUT, P, LAYERS, KEYS, CORE, MAIN, TAGS, GROUPS, HERE, MODEL, data, save,
                     arrays, blocks, inputs, load, meta, check_data, require, sources, tensor, to_numpy)
from capture050 import fit, distance
from geometry048 import gaussian, distances, centered
from evaluate048 import cut, threshold_map, avg, roc_auc
from uncertainty048 import bootstrap, resample, ci

C = yaml.safe_load((HERE/"verify.yaml").read_text("utf-8"))
S = sources("spatial050.py","verify.yaml")
KEYS_EXTRA = [k+"_"+r for k in C["source_layers"] for r in C["representations"]]


def manual(net,x):
    b = net.backbone
    a = b.features[:34](net.normalize(x))
    last = b.features[34](a)
    h = b.features[35](last.clone())
    grid = b.features[36](h)
    require(list(grid.shape[1:]) == C["shapes"]["pool"],"grid size")
    fc = b.classifier[:5](b.avgpool(grid).flatten(1))
    logits = b.classifier[5:](fc)
    out = dict(relu53=a.mean((2,3)), relu54=h.mean((2,3)), pre54=last.mean((2,3)),
               fc7=fc, logits=logits, pred=logits.argmax(1))
    for k,g in [("relu53",b.features[36](a)),("relu54",grid)]:
        out[k+"_pooled_mean"] = g.mean((2,3))
        out[k+"_native_grid"] = g.flatten(1)
        require(out[k+"_native_grid"].shape[1] == C["shapes"]["full"],k)
    return out


@torch.inference_mode()
def observe(net,x,pace):
    return arrays([to_numpy(manual(net,tensor(x[sl]))) for sl in blocks(len(x),pace)])


def dual_fit(x,y):
    x = x.astype(float)
    mu,sd = x.mean(0),x.std(0,ddof=1)
    sd[sd<=Q["floor"]] = 1.
    z = (x-mu)/sd
    means = np.stack([z[y==j].mean(0) for j in np.unique(y)])
    r = z-means[y]
    gram = r @ r.T
    gram.flat[::len(r)+1] += (len(r)-len(means))*Q["ridge"]
    return dict(mu=mu,sd=sd,means=means,res=r,chol=cholesky(gram,lower=True))


def dual_score(x,c,model):
    chunks = []
    for i in range(0,len(x),C["dual_batch"]):
        sl = slice(i,i+C["dual_batch"])
        v = (x[sl]-model["mu"])/model["sd"]-model["means"][c[sl]]
        u = solve_triangular(model["chol"],(v @ model["res"].T).T,lower=True)
        # Woodbury identity for the pooled within-class scatter plus ridge I.
        d = ((v*v).sum(1)-(u*u).sum(0))/Q["ridge"]
        require(np.all(np.isfinite(d)) and d.min()>=-1e-7,"invalid dual distance")
        chunks.append(d)
    return np.concatenate(chunks)


def verify(obs,raw,explicit):
    require(np.array_equal(obs["pred"],raw["pred"]), "manual prediction")
    sel = np.unique(np.r_[np.arange(0,len(obs["pred"]),C["sample_step"]),len(obs["pred"])-1])
    c = obs["pred"][sel]
    z = obs["logits"][sel].astype(float)
    scores = dict(msp=1-softmax(z,axis=1).max(1),gap=-np.diff(np.sort(z,axis=1)[:,-2:]).ravel())
    for k,g in explicit.items():
        d = distances(centered(obs[k][sel],g),g["means"],g["prec"])
        scores[k],scores[k+"_near"] = d[np.arange(len(sel)),c],d.min(1)
    errors = {}
    for k in KEYS:
        a,b = scores[k],raw[k][sel]
        np.testing.assert_allclose(a,b,rtol=C["relative_tolerance"],atol=C["absolute_tolerance"])
        errors[k] = float(np.max(np.abs(a-b)/np.maximum(1.,abs(b))))
    return dict(sampled=len(sel),max_error=max(errors.values()),by_key=errors)


def collect():
    check_data()
    net,pace = data.classifier(MODEL),data.Pace()
    normal = data.clean("normal")
    x,ctx = inputs(Q["fit"],normal)
    a = observe(net,x,pace)
    print("fit forward",len(x),pace.maximum,flush=True)
    y = ctx["label"]
    explicit = {k:gaussian(a[k],y) for k in LAYERS}
    models = {k:(dual_fit if k.endswith("grid") else fit)(a[k],y) for k in KEYS_EXTRA}
    del x,a
    print("dense and dual fitted",flush=True)
    for tag in CORE:
        path = OUT/"spatial"/(tag+".npz")
        stamp = dict(source=S,tag=tag,original=data.digest(OUT/"scores"/(tag+".npz")))
        if path.with_suffix(".json").is_file():
            data.read_pack(path, stamp)
            continue
        start = time.perf_counter()
        x,_ = inputs(tag,normal)
        a = observe(net,x,pace)
        audit = verify(a,load(tag),explicit)
        scores = {k:(dual_score(a[k],a["pred"],m) if k.endswith("grid") else
                     distance(a[k],a["pred"],m)[0]) for k,m in models.items()}
        elapsed = time.perf_counter()-start
        data.store_pack(path,scores,dict(stamp,audit=audit,seconds=elapsed,peak_C=pace.maximum))
        print(tag,len(x),round(elapsed,2),pace.maximum,audit["max_error"],flush=True)
        del x,a


def read_extra(tag):
    return data.read_pack(OUT/"spatial"/(tag+".npz"),dict(source=S,tag=tag,
                            original=data.digest(OUT/"scores"/(tag+".npz"))))


def summarize():
    items = {tag:dict(load(tag),**read_extra(tag)) for tag in CORE}
    base = items["normal"]
    valid = np.isin(base["fold"],list(MAIN))
    weights,lookup = resample(base,MAIN)
    rows, stats, draws = [], [], {}
    for k in [*C["source_layers"],*KEYS_EXTRA]:
        t = threshold_map(base,k,MAIN,P["alpha"])
        fp = base[k] > t[base["fold"]]
        for tag in TAGS:
            a = items[tag]
            use = valid[a["ids"]]
            ok = a["success"] & use
            v,z = a[k][ok],base[k][a["ids"][use]]
            hit = v > t[a["fold"][ok]]
            rows.append(dict(method=k,tag=tag,n=len(z),success=len(v),alarms=hit.sum(),auroc=roc_auc(v,z),
                             tpr=avg(hit),scan5=avg(v>cut(z,P["alpha"],False)),fpr=avg(fp[valid])))
        r = rows[-len(TAGS):]
        stats.append(dict(method=k,auroc=avg([u["auroc"] for u in r]),tpr=avg([u["tpr"] for u in r]),
                          scan5=avg([u["scan5"] for u in r]),normal=avg(fp[valid]),
                          tpr4=avg([u["tpr"] for u in r[:3]]),tpr8=avg([u["tpr"] for u in r[3:6]]),
                          cw=r[-2]["tpr"],deepfool=r[-1]["tpr"]))
        draws[k] = bootstrap(items,k,MAIN,weights,lookup,P["alpha"])[0]
    save("spatial_cells",rows)
    s = save("spatial_summary",stats).set_index("method")
    intervals = []
    for key in C["source_layers"]:
        target = key+"_native_grid"
        for ref in (key,key+"_pooled_mean"):
            lo,hi = ci(draws[target]-draws[ref])
            intervals.append(dict(method=target,ref=ref,difference=s.tpr[target]-s.tpr[ref],low=lo,high=hi))
    save("spatial_intervals",intervals)
    print((s*100).round(2).to_string(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(Q["threads"])
    with threadpool_limits(Q["threads"]):
        collect()
        summarize()
