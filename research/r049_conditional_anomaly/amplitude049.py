"""Condition normal feature-distance scales on simple radiometric statistics."""
import numpy as np
from threadpoolctl import threadpool_limits
from base049 import (Q, data, OUT, TAGS, P, inputs, require, load_result, pilot_part, compare,
                     save, sources)

KEYS = Q["primary"] + Q["controls"]
SOURCE = sources("amplitude049.py")


def brightness(x):
    flat = x.reshape(len(x), -1)
    u = flat.mean(1, dtype=float)
    s = flat.std(1, dtype=float)
    r = dict(mean=u, median=np.median(flat, axis=1).astype(float), std=s,
             contrast=s/np.maximum(u,Q["floor"]))
    for k in ("mean","median","std"):
        r["log_"+k] = np.log(np.maximum(r[k],Q["floor"]))
    return r


def prepare(tag, normal):
    path = OUT/"amplitude"/(tag+".npz")
    meta = dict(source=SOURCE, tag=tag)
    if path.with_suffix(".json").is_file():
        return data.read_pack(path,meta)
    x,ctx = inputs(tag,normal)
    a = load_result(tag)
    if "ids" in ctx:
        require(np.array_equal(a["ids"],ctx["ids"]),tag)
    v = brightness(x)
    data.store_pack(path,v,meta)
    return v


def fit(a):
    rng = np.random.default_rng(Q["seed"])
    y = np.column_stack([np.log(a[k]) for k in KEYS])
    y -= y.mean(0)
    perm = rng.permutation(len(y))
    models = {}
    rows = []
    for k in Q["conditions"]:
        u, s = a[k].mean(), a[k].std(ddof=1)
        z = (a[k]-u)/s
        for mode, mat in [("linear",z[:,None]),("curve",np.column_stack((z,z*z))),
                          ("random",np.column_stack((z,z*z))[perm])]:
            x = mat-mat.mean(0)
            w = np.linalg.solve(x.T @ x+Q["smoothing"]*np.eye(x.shape[1]), x.T @ y)
            models[k+"_"+mode] = k,u,s,w
            for j,key in enumerate(KEYS):
                rows.append(dict(signal=key,condition=k,kind=mode,mu=u,std=s,
                                 slope=w[0,j], quadratic=w[-1,j] if len(w)>1 else 0))
    save("amplitude_fits",rows)
    return models


def apply(a,models):
    r = {}
    for name, (k,u,s,w) in models.items():
        z = (a[k]-u)/s
        pred = np.column_stack((z,z*z))[:,:len(w)] @ w
        for j,key in enumerate(KEYS):
            r[key+"_"+name] = np.log(a[key])-pred[:,j]
    return r


def run():
    normal = data.clean("normal")
    items = {t:pilot_part(dict(load_result(t), **prepare(t,normal))) for t in ["normal",*TAGS]}
    models = fit(items["normal"])
    for a in items.values():
        r = apply(a,models)
        a.update(r)
    tbl = compare(items,[*KEYS,*r],"pilot_amplitude")
    print((100*tbl.groupby(tbl.index.str.split("_log_").str[0]).head(1).head(10)).round(2).to_string())
    print((100*tbl.loc[[*KEYS,*(k+"_log_median_curve" for k in KEYS)]]).round(2).to_string())


if __name__ == "__main__":
    with threadpool_limits(Q["threads"]):
        run()
