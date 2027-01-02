"""Single-class density on the frozen correlations before the dependence head."""
import yaml
import torch
from range102 import (D, HERE, OUT, P, Source, base, check, development, digest, hash_array,
                      load, noisy, np, read, setup, write)
from depend102 import DEV, TYPES, channels, paced

G = yaml.safe_load((HERE/"gram.yaml").read_text(encoding="utf-8"))


def signature(ds):
    return dict(code=digest(HERE/"gram102.py"), config=digest(HERE/"gram.yaml"),
                noise=digest(HERE/"range102.py"), dep=digest(OUT/ds/"depend"/"lock.json"))


@torch.inference_mode()
def extract(src, state, x):
    net, enc = state
    rows = {k: [] for k in TYPES}
    ix = torch.triu_indices(D["channels"], D["channels"], 1, device=DEV)
    for b in torch.from_numpy(x).split(D["batch"][src.ds]):
        with paced(src.pace):
            feats = channels(net, b.to(DEV))
            for k in TYPES:
                y = enc[k].net(feats[k]).flatten(2)
                y = torch.nn.functional.normalize(y-y.mean(2, keepdim=True), dim=2, eps=1.e-6)
                gram = y @ y.transpose(1, 2)
                if not rows[k]:
                    torch.testing.assert_close(enc[k].readout(gram.flatten(1)).flatten(), enc[k](feats[k]))
                rows[k].append(gram[:, ix[0], ix[1]].cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


def estimate(x):
    x = x.astype(float)
    mu, sd = x.mean(0), x.std(0, ddof=1).clip(min=1.e-8)
    z = (x-mu)/sd
    cov = z.T @ z / (len(x)-1)+G["ridge"]*np.eye(z.shape[1])
    inv = np.linalg.inv(cov)
    check(np.abs(cov @ inv-np.eye(len(mu))).max() < 1.e-6, "covariance")
    return dict(mu=mu, sd=sd, inv=inv)


def distances(obs, params):
    values = []
    for k, p in params.items():
        z = (obs[k.removesuffix("_clean")]-p["mu"])/p["sd"]
        values.append(np.log(((z @ p["inv"])*z).mean(1).clip(min=1.e-16)))
    return np.column_stack(values)


def combine(v, md_log, dep, median, scale):
    z = (v-median)/scale
    md = (md_log-dep["median"][-1])/dep["scale"][-1]
    return np.column_stack([v, np.maximum(z, md[:, None])])


def fit(ds):
    src = Source(ds)
    path = OUT/ds/"gram"
    path.mkdir(exist_ok=True)
    dep, state = load(src)
    if (path/"lock.json").exists():
        restore(src)
        return
    sig = signature(ds)
    x = src.images("fit")[0]
    rng = np.random.default_rng(G["seed"])
    blocks = [extract(src, state, noisy(x, group, rng)) for group in G["reference"]]
    params = {k: estimate(np.concatenate([b[k] for b in blocks])) for k in TYPES}
    params["both_clean"] = estimate(blocks[0]["both"])
    np.savez_compressed(path/"params.npz", **{k+"__"+field: p for k, item in params.items()
                                             for field, p in item.items()})
    dev = development(src)
    check(read(OUT/ds/"depend"/"fit.json")["dev_hash"] == hash_array(dev), "development split")
    d = distances(extract(src, state, dev), params)
    median, q = np.quantile(d, [.5, D["percentile"]], axis=0)
    scale = q-median
    check((scale > 0).all(), "constant")
    cal, info = src.images("cal17")
    v = distances(extract(src, state, cal), params)
    with np.load(OUT/ds/"depend"/"cal.npz") as f:
        np.testing.assert_array_equal(f["ids"], info["ids"])
        values = combine(v, f["values"][:, 3], dep, median, scale)
    np.savez_compressed(path/"cal.npz", **info, values=values)
    check(sig == signature(ds) and np.isfinite(values).all(), "freeze")
    names = ["gram_"+k for k in params]
    names += ["joint_"+k for k in names]
    write(path/"lock.json", dict(code=sig, names=names, params=digest(path/"params.npz"),
          keys=list(params), median=median.tolist(), scale=scale.tolist(), n=len(x),
          cuts=base.cuts(values, True).tolist(), cal=digest(path/"cal.npz")))
    print(ds, "frozen", digest(path/"lock.json"), flush=True)


def restore(src):
    path = OUT/src.ds/"gram"
    dep, state = load(src)
    s = read(path/"lock.json")
    check(s["code"] == signature(src.ds) and digest(path/"params.npz") == s["params"]
          and digest(path/"cal.npz") == s["cal"], "gram lock")
    with np.load(path/"cal.npz") as f:
        np.testing.assert_array_equal(f["ids"], src.ids["cal17"])
        np.testing.assert_array_equal(s["cuts"], base.cuts(f["values"], True))
    with np.load(path/"params.npz") as f:
        params = {k: {j: f[k+"__"+j] for j in ("mu", "sd", "inv")} for k in s["keys"]}
    return s, dep, state, params


if __name__ == "__main__":
    setup()
    for dsname in P["datasets"]:
        fit(dsname)
