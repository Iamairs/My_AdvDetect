"""Predict normal log anomaly depth using a different set of scenes from covariance fitting."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from base048 import P, OUT, TAGS, data, config, table
from path048 import load, run as generate
from geometry048 import gaussian, centered, distances
from pilot import pilot

Q = config("depth.yaml")
LAYERS = Q["early"] + Q["late"]


def layers(obs, models):
    out = {}
    for k, g in models.items():
        r = centered(obs[k], g)
        d = distances(r, g["means"], g["prec"])
        out[k] = d[np.arange(len(r)), obs["pred"]]
        if k in Q["early"]:
            out[k+"_near"] = d.min(1)
            out[k+"_global"] = ((r @ g["all_prec"])*r).sum(1)
    return {k:np.log(np.maximum(d, Q["floor"])) for k,d in out.items()}


def fit_models(fit):
    models = {}
    for k in LAYERS:
        g = gaussian(fit[k], fit["label"])
        h = centered(fit[k], g)
        cov = h.T @ h/(len(h)-1) + P["ridge"]*np.eye(h.shape[1])
        g["all_prec"] = np.linalg.inv(cov)
        models[k] = g
    return models


def solve(x, y):
    x, y = x-x.mean(0), y-y.mean(0)
    return np.linalg.solve(x.T @ x+Q["ridge"]*np.eye(x.shape[1]), x.T @ y)


def design(ref):
    rng = np.random.default_rng(Q["shuffled_seed"])
    y = np.column_stack([ref[k] for k in Q["late"]])
    perm = rng.permutation(len(y))
    models = {}
    for tag in ("", "_near", "_global"):
        keys = [k+tag for k in Q["early"]]
        x = np.column_stack([ref[k] for k in keys])
        models["cond"+tag] = keys, solve(x,y)
        models["shuffle"+tag] = keys, solve(x[perm],y)
        for k in keys:
            models["given_"+k] = [k], solve(ref[k][:,None], y)
    return models


def adjust(obs, weights):
    out = dict(obs)
    for name, (keys, w) in weights.items():
        pred = np.column_stack([obs[k] for k in keys]) @ w
        for i, k in enumerate(Q["late"]):
            out[k+"_"+name] = obs[k]-pred[:,i]
    for k in Q["late"]:
        for e in Q["early"]:
            for a in Q["fixed_exponents"]:
                out[f"{k}_minus_{a}_{e}"] = obs[k]-a*obs[e]
    return out


def run():
    dev = Q["reference_role"]
    generate([dev], "pilot")
    models = fit_models(load("fit"))
    w = design(layers(load(dev), models))
    table("depth_weights", [dict(model=name, layer=k, **dict(zip(keys, v[:, i])))
                           for name,(keys, v) in w.items() for i,k in enumerate(Q["late"])])
    items = {}
    for tag in ["normal", *TAGS]:
        a = load(tag)
        score = adjust(layers(a, models), w)
        items[tag] = {**{k:v for k,v in a.items() if v.ndim==1}, **score}
    pilot(lambda t:items[t], list(score), name="pilot_depth")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(3):
        run()
