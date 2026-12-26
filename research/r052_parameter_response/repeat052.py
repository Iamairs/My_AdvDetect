"""Vary only the filter direction draw. Calibrate each run on the same disjoint fold."""
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from threadpoolctl import threadpool_limits
import yaml

from common052 import (HERE, OUT, K, R, P, TAGS, E, data, Dataset, require, classifier, setup,
                       signatures, source, fingerprint, table)
from response052 import Probe, Pace, capture, orthogonal
from fit052 import fit_one, load_fit, block, BASIS, views
from score052 import read, energy
from evaluate051 import thresholds, mean
from diagnose051 import auc

S = yaml.safe_load((HERE/"sensitivity.yaml").read_text("utf-8"))
SEEDS = [K["basis_seed"], *S["extra_seeds"]]
ROLES = S["roles"]
TARGET = OUT/"stability"
FILES = signatures("sensitivity.yaml","fit052.py","response052.py","score052.py","repeat052.py")


def controls(j, z, fit, widths):
    """Remove common logit shifts or off-diagonal terms from the projection."""
    d = j.shape[-1]
    k = int(d*K["quiet_fraction"])
    v = fit["basis"][:,:k]
    proj = j@v
    e = energy(j).sum(1)
    low = energy(proj).sum(1)
    rand = energy(j@v[fit["perm"]]).sum(1)
    # Subtract the squared norm of the vector common to all ten outputs.
    def centered_energy(x, total):
        return total - x.shape[1]*energy(x.mean(1,dtype=float))
    denom = centered_energy(j,e)
    require(np.all(e>0) and np.all(denom>0), "zero logit sensitivity")
    center = centered_energy(proj,low)/denom
    marginal = np.einsum("ncd,ncd->nd", j,j,dtype=float)
    leverage = energy(v)
    bounds = np.cumsum([0,*widths])
    require(bounds[-1]==d, "layer widths")
    by_layer = np.repeat([leverage[a:b].mean() for a,b in zip(bounds,bounds[1:])],widths)
    return dict(kernel_flat=energy(views(z,j)[0]@v), kernel_all_share=low/e,
                kernel_all_random_share=rand/e, centered=center,
                diagonal=(marginal@leverage)/e, layer_only=(marginal@by_layer)/e,
                smallest_diagonal=marginal[:,fit["diag"][:k]].sum(1)/e)


def identity(seed):
    return dict(seed=seed, source=FILES, initial_basis=data.digest(BASIS), weight=P["weight"])


def train(probe, seed, pace):
    if seed==SEEDS[0]:
        return block(load_fit(),"kernel"), BASIS
    path = TARGET/str(seed)/"basis.npz"
    x,y,scene = source("fit")
    meta = dict(identity(seed), fit=fingerprint(x), labels=fingerprint(y), n=len(x),
                scenes=len(np.unique(scene)))
    if path.exists() and path.with_suffix(".json").exists():
        return data.read_pack(path,meta),path
    obs = capture(probe,x,pace)
    fit,info = fit_one(obs["kernel"],obs["z"],y)
    data.store_pack(path,fit,dict(meta,trace_fraction=info["trace_fraction"],peak_C=pace.maximum))
    print("fitted",seed,info["trace_fraction"],flush=True)
    return fit,path


def keys_for(role):
    return ("calibration","normal") if role=="calibration" else ("held",role)


def score_all(seed, probe, pace, datasets):
    params,file = train(probe,seed,pace)
    basename = data.digest(file)
    for role in ROLES:
        path = TARGET/str(seed)/(role+".npz")
        split,t = keys_for(role)
        orig = read(split,t)
        x,ctx = datasets[split].get(t)
        for k in ctx:
            np.testing.assert_array_equal(ctx[k], orig[k])
        meta = dict(identity(seed),basis=basename,tag=role,images=fingerprint(x))
        if path.exists() and path.with_suffix(".json").exists():
            data.read_pack(path,meta)
            continue
        tic = time.perf_counter()
        obs = capture(probe,x,pace)
        np.testing.assert_array_equal(obs["z"].argmax(1),orig["pred"])
        scores = controls(obs["kernel"],obs["z"],params,K["channels"])
        require(list(scores)==S["diagnostics"] and all(np.isfinite(v).all() for v in scores.values()), role)
        if seed==SEEDS[0]:
            for k in ("kernel_flat","kernel_all_share"):
                np.testing.assert_allclose(scores[k],orig[k],rtol=2e-5)
        data.store_pack(path,dict(scores,ids=ctx["ids"],success=ctx["success"]),
                        dict(meta,peak_C=pace.maximum,elapsed=time.perf_counter()-tic))
        print("scored",seed,role,flush=True)


def load(seed, role):
    name = TARGET/str(seed)
    path = BASIS if seed==K["basis_seed"] else name/"basis.npz"
    return data.read_pack(name/(role+".npz"),dict(identity(seed),basis=data.digest(path),tag=role))


def report():
    rows, pairs = [],[]
    for seed in SEEDS:
        a = {role:load(seed, role) for role in ROLES}
        for role in ROLES:
            ref = read(*keys_for(role))
            for k in ("ids","success"):
                np.testing.assert_array_equal(a[role][k],ref[k])
            mask = ref["success"] if role in TAGS else slice(None)
            for key in S["diagnostics"]:
                corr = spearmanr(a[role][key][mask],ref["kernel_all_share"][mask]).statistic
                pairs.append(dict(seed=seed,method=key,tag=role,n=len(a[role][key][mask]),
                                  corr_with_original_share=corr))
        for key in S["diagnostics"]:
            limit = thresholds(a["calibration"],key)[0]
            p = {t:a[t][key][a[t]["success"]] for t in TAGS}
            tp = {t:mean(p[t]>limit) for t in TAGS}
            fp = {t:mean(a[t][key]>limit) for t in ROLES if t not in TAGS}
            rows.append(dict(seed=seed,method=key,threshold=limit,
                             auc=mean([auc(x,a["normal"][key]) for x in p.values()]),
                             tpr=mean(list(tp.values())),six=mean([tp[t] for t in TAGS[:6]]),
                             **tp,**fp))
    table("stability/ranks",pairs)
    frame = table("stability/seeds",rows)
    print(frame[["seed","method","auc","tpr","six","cw","deepfool","normal","external",
                 "gaussian4","speckle"]].round(4).to_string(index=False),flush=True)


def main():
    setup()
    require(len(set(SEEDS))==len(SEEDS) and E["primary"] in S["diagnostics"],"seeds")
    datasets = {k:Dataset(k) for k in ("held","calibration")}
    probe,pace=Probe(classifier()),Pace()
    for seed in SEEDS:
        if seed != K["basis_seed"]:
            rng = torch.Generator().manual_seed(seed)
            probe.basis = [orthogonal(m.weight,rng) for m in probe.layers]
        score_all(seed,probe,pace,datasets)
    report()


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
