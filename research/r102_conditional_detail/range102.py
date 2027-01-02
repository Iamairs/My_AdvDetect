"""Compare normal score scales with and without independent sensor noise."""
import yaml
import numpy as np
from scipy.ndimage import convolve1d
from depend102 import (D, HERE, OUT, P, Source, base, check, compute, development, digest,
                       hash_array, load, read, setup, write)

R = yaml.safe_load((HERE/"range.yaml").read_text(encoding="utf-8"))


def signature(ds):
    return dict(code=digest(HERE/"range102.py"), config=digest(HERE/"range.yaml"),
                upstream=digest(OUT/ds/"depend"/"lock.json"))


def noisy(x, kind, rng):
    if kind == "clean":
        return x
    if kind == "uniform":
        b = rng.uniform(-1., 1., x.shape).astype(np.float32)
    else:
        b = rng.standard_normal(x.shape, dtype=np.float32)
    if kind == "smooth":
        for axis in (-2, -1):
            b = convolve1d(b, R["kernel"], axis=axis, mode="reflect")
        sd = P["controls"]["gaussian_std_255"]
    else:
        sd = rng.uniform(D["min_rms_255"], D["max_rms_255"], (len(x), 1, 1, 1)).astype(np.float32)
    b /= np.sqrt(np.mean(b*b, axis=(2, 3), keepdims=True))
    return np.clip(x+(sd/255.)*b, 0, 1)


def scores(v, dep, limits):
    z = (v[:, :4]-dep["median"])/dep["scale"]
    lo, hi = limits
    check(hi > lo, "spread")
    scaled = (v[:, 0]-lo)/(hi-lo)
    return np.column_stack([np.maximum(z[:, 3], scaled),
                            np.where(v[:, 0] > 0, np.maximum(z[:, 0], z[:, 3]), z[:, 3])])


def fit(ds):
    src = Source(ds)
    dep, state = load(src)
    path = OUT/ds/"range"
    path.mkdir(exist_ok=True)
    sig = signature(ds)
    if (path/"lock.json").exists():
        check(sig == read(path/"lock.json")["signature"], "lock")
        return
    x = development(src)
    check(hash_array(x) == read(OUT/ds/"depend"/"fit.json")["dev_hash"], "development")
    rng = np.random.default_rng(R["seed"])
    norms = {}
    for group in R["groups"]:
        v = compute(src, state, noisy(x, group, rng), np.ones(len(x)))[:, 0]
        norms[group] = np.quantile(v, [.5, D["percentile"]]).tolist()
    np.testing.assert_allclose(norms["clean"], [dep["median"][0], dep["median"][0]+dep["scale"][0]])
    limits = np.max(list(norms.values()), axis=0).tolist()
    with np.load(OUT/ds/"depend"/"cal.npz") as f:
        cuts = base.cuts(scores(f["values"], dep, limits), True)
    check(sig == signature(ds), "changed")
    write(path/"lock.json", dict(signature=sig, norms=norms, limits=limits, cuts=cuts.tolist(),
                                 names=[R["primary"], *R["controls"]]))
    print(ds, norms, cuts, flush=True)


if __name__ == "__main__":
    setup()
    for dataset in P["datasets"]:
        fit(dataset)
