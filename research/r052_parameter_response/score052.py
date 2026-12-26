"""Score each chip with the fixed normal model only. Targets are attached afterwards."""
import argparse
import time

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from common052 import (P, R, K, E, OUT, TAGS, Dataset, classifier, source, setup,
                       filename, data, require, fingerprint, signatures)
from response052 import Probe, Pace, capture
from fit052 import load_fit, BASIS, block, views, unit

SOURCE = signatures("score052.py","fit052.py","response052.py")


def energy(x):
    return np.einsum("...d,...d->...", x,x,dtype=float)


def method_scores(kind,params,z,j):
    # Squared sensitivities correspond to independent unit-variance coefficients.
    n, d = len(z), j.shape[-1]
    k = int(K["quiet_fraction"]*d)
    v = params["basis"][:,:k]
    r = v[params["perm"]]
    win = z.argmax(1)
    if kind == "head":
        g = gap = ce = j
    else:
        g, gap, ce = views(z,j)
    u = g @ params["basis"]
    corr = unit(g) @ params["mean"].T
    loss = unit(ce) @ params["loss"].T
    fc = unit(u[:,:k]) @ params["flat_mean"].T
    row = np.arange(n)
    total = energy(g)
    quiet = energy(u[:,:k])
    perm = energy(g @ r)
    out = dict(flat=quiet, share=quiet/np.maximum(total,K["floor"]),
               total=total, random=perm, random_share=perm/np.maximum(total,K["floor"]),
               diagonal=energy(g[:,params["diag"][:k]]), steep=energy(u[:,k:]),
               corr=1-corr[row,win], best=1-corr.max(1), flat_corr=1-fc[row,win],
               loss=1-loss[row,win], clc=1-loss.max(1))
    for frac in K["quiet_fractions"]:
        width = int(d*frac)
        out["bottom"+str(round(frac*100))] = energy(u[:,:width])
    if kind != "head":
        # Sensitivity of all ten logits rather than a selected class.
        tot = energy(j).sum(1)
        full = energy(j @ v).sum(1)
        out.update(all_total=tot, all_flat=full, all_share=full/np.maximum(tot,K["floor"]),
                   all_random=energy(j @ r).sum(1), margin_flat=energy(gap@v), margin=energy(gap),
                   loss_flat=energy(ce@v), loss_total=energy(ce))
    return {kind+"_"+k:v for k,v in out.items()}


def score_batch(observations, params):
    z = observations["z"].astype(float)
    row = np.arange(len(z))
    pred, runner = np.argsort(-z,kind="stable")[:,:2].T
    scores = dict(pred=pred, runner=runner, confidence=softmax(z,axis=1)[row,pred],
                  gap=z[row,runner]-z[row,pred])
    for name in ("kernel","gain","head"):
        scores.update(method_scores(name,block(params,name),z,observations[name]))
    require(all(v.shape==(len(z),) and np.isfinite(v).all() for v in scores.values()),"scores")
    return scores


def metadata(split,tag):
    return dict(split=split, tag=tag, source=SOURCE, basis=data.digest(BASIS), weight=P["weight"])


def read(split, tag="normal"):
    return data.read_pack(filename(split,tag),metadata(split,tag))


def rates(a):
    out = {}
    for kind in ("kernel","gain"):
        v = lambda key: a[kind+"_"+key].mean()
        out[kind+"_rms"] = float(np.sqrt(v("all_flat")/v("all_random")))
        out[kind+"_pred_rms"] = float(np.sqrt(v("flat")/v("random")))
    return out


def run(split, tags):
    setup()
    require(split in ("dev","screen","calibration","held"), split)
    if split in ("dev","calibration"):
        require(tags==["normal"], "clean only")
    dataset = Dataset(split) if split!="dev" else None
    probe,pace = Probe(classifier()), Pace()
    params = load_fit()
    for t in tags:
        path = filename(split,t)
        tic = time.perf_counter()
        if split=="dev":
            x,y,s = source("dev")
            info = dict(label=y,scene=s)
        else:
            x,info = dataset.get(t)
        md = dict(metadata(split,t), images=fingerprint(x))
        if path.exists() and path.with_suffix(".json").exists():
            saved = data.read_pack(path,md)
            for k in info:
                require(np.array_equal(info[k],saved[k]), (t,k))
            print(split,t,"verified",flush=True)
            continue
        obs = capture(probe,x,pace)
        a = score_batch(obs,params)
        # Exactly the same images as in r051. No label is passed to score_batch.
        require(not set(a)&set(info), "duplicate field")
        a.update(info)
        different = int((a["pred"]!=a.get("historical_pred",a["pred"])).sum())
        hits = int(a["success"].sum()) if t in TAGS else 0
        rate = rates(a)
        data.store_pack(path, a, dict(md, n=len(x), changed=different, successful=hits,
                                     peak_C=pace.maximum, seconds=time.perf_counter()-tic,**rate))
        print(split, t, len(x), "changed",different,"success",hits, "ratio",
              {k:round(v,3) for k,v in rate.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("tags", nargs="*")
    args=parser.parse_args()
    tags = args.tags or (["normal"] if args.split in ("dev","calibration")
                         else ["normal",*TAGS,*P["controls"]])
    require(set(tags)<=set(["normal",*TAGS,*P["controls"],*["q8_"+t for t in E["quantization"]]]),"tags")
    with threadpool_limits(R["cpu_threads"]):
        run(args.split,tags)
