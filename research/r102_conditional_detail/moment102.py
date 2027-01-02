"""Log-Euclidean second moments of paired channel responses to conditional draws."""
import sys
import yaml
from response102 import (Responses, S, DEV, HERE, OUT, P, TARGET, Source, base, check, digest, hash_array,
                         locked, np, noise, N, paced, read, setup, torch, write, signature as original)
from depend102 import development

M = yaml.safe_load((HERE/"moment.yaml").read_text(encoding="utf-8"))
KEYS = ["log_matrix", "log_diag", "cosine", "static_matrix"]


def signature(ds):
    return dict(code=digest(HERE/"moment102.py"), config=digest(HERE/"moment.yaml"),
                base=original(ds), dev=digest(HERE/"depend102.py"), dev_spec=digest(HERE/"depend.yaml"))


def descriptors(a, full):
    h = a.flatten(2)
    c = (h @ h.transpose(1, 2)/h.shape[2]).cpu().double()
    idx = torch.triu_indices(c.shape[1], c.shape[1])
    diag = c.diagonal(dim1=1, dim2=2)
    floor = diag.mean(1, keepdim=True).clamp_min(1.e-12)*M["floor"]
    lam, q = torch.linalg.eigh(c)
    log_c = (q * (lam.clamp_min(0)+floor).log()[:, None]) @ q.transpose(1, 2)
    out = log_c[:, idx[0], idx[1]]
    if not full:
        return dict(static_matrix=out)
    dev = (diag+floor).sqrt()
    cosine = c / (dev[:, :, None]*dev[:, None])
    return dict(log_matrix=out, log_diag=2*dev.log(), cosine=cosine[:, idx[0], idx[1]])


class Probe(Responses):
    @torch.inference_mode()
    def extract(self, x):
        rows = []
        for b in torch.from_numpy(x).split(M["batch"][self.src.ds]):
            with paced(self.src.pace):
                y = b.to(DEV)
                views = self.det.sampler(y)[:, :S["views"]]
                self.det.forward(torch.cat([y[:, None], views], 1).flatten(0, 1))
                h = self.taps[M["stage"]].unflatten(0, (len(y), 1+S["views"]))
                self.taps.clear()
                delta = h[:, 0]-h[:, 1:].mean(1)
                rows.append({**descriptors(delta, True), **descriptors(h[:, 0], False)})
        return {k: torch.cat([r[k] for r in rows]).numpy() for k in KEYS}


def estimate(x):
    mu, sd = x.mean(0), x.std(0, ddof=1).clip(min=1.e-8)
    z = (x-mu)/sd
    cov = z.T @ z/(len(x)-1)+M["ridge"]*np.eye(z.shape[1])
    inv = np.linalg.inv(cov)
    check(np.abs(cov @ inv-np.eye(len(mu))).max() < 1.e-6, "covariance")
    return dict(mu=mu, sd=sd, inv=inv)


def score(data, params):
    cols = []
    for k in KEYS:
        p = params[k]
        z = (data[k]-p["mu"])/p["sd"]
        cols.append(np.log(((z @ p["inv"])*z).mean(1).clip(min=1.e-16)))
    return np.column_stack(cols)


def combine(v, md, median, scale):
    raw = np.column_stack([v, np.log(md.astype(float).clip(min=1.e-16))])
    z = (raw-median)/scale
    return np.column_stack([v, np.maximum(z[:, :-1], z[:, -1:])])


def fit(ds):
    src = Source(ds)
    path = OUT/ds/"moment"
    path.mkdir(exist_ok=True)
    locked(src)
    if (path/"lock.json").exists():
        restore(src)
        return
    sig = signature(ds)
    model = Probe(src)
    gen = torch.Generator(device=DEV).manual_seed(S["seed"])
    tr = torch.from_numpy(src.images("fit")[0]).to(DEV)
    ix = torch.randperm(len(tr), device=DEV, generator=gen)[:S["fit"][ds]]
    x = tr[ix]
    y = torch.randint(1, N, (len(x),), generator=gen, device=DEV)
    aug = noise(x, y, gen)
    orig = read(OUT/ds/"response"/"lock.json")
    check(hash_array(ix.cpu().numpy()) == orig["train"], "training set")
    data = model.extract(torch.cat([x, aug]).cpu().numpy())
    params = {k: estimate(v) for k, v in data.items()}
    print(ds, "fit", len(x), flush=True)
    np.savez(path/"params.npz", **{k+"__"+field: p for k, item in params.items()
                                  for field, p in item.items()})
    dev = development(src)
    dev_md = model.det.run(dev)["values"][:, 0]
    d = np.column_stack([score(model.extract(dev), params), np.log(dev_md.astype(float).clip(min=1.e-16))])
    median, q = np.quantile(d, [.5, 1-base.S["alpha"]], axis=0)
    scale = q-median
    check((scale > 0).all(), "constant")
    cal, info = src.images("cal17")
    v = score(model.extract(cal), params)
    with np.load(base.OUT/ds/TARGET/"cal.npz") as f:
        np.testing.assert_array_equal(f["ids"], info["ids"])
        values = combine(v, f["values"][:, 0], median, scale)
    np.savez_compressed(path/"cal.npz", **info, values=values)
    check(sig == signature(ds) and np.isfinite(values).all(), "freeze")
    names = KEYS+["joint_"+k for k in KEYS]
    write(path/"lock.json", dict(code=sig, names=names, params=digest(path/"params.npz"),
          median=median.tolist(), scale=scale.tolist(), n=len(x), dev=hash_array(dev),
          cuts=base.cuts(values, True).tolist(), cal=digest(path/"cal.npz")))
    print(ds, "frozen", digest(path/"lock.json"), flush=True)


def restore(src):
    path = OUT/src.ds/"moment"
    locked(src)
    s = read(path/"lock.json")
    check(s["code"] == signature(src.ds) and digest(path/"params.npz") == s["params"]
          and digest(path/"cal.npz") == s["cal"], "moment lock")
    with np.load(path/"cal.npz") as f:
        np.testing.assert_array_equal(f["ids"], src.ids["cal17"])
        np.testing.assert_array_equal(s["cuts"], base.cuts(f["values"], True))
    with np.load(path/"params.npz") as f:
        params = {k: {j: f[k+"__"+j] for j in ("mu", "sd", "inv")} for k in KEYS}
    return s, Probe(src), params


if __name__ == "__main__":
    setup()
    for dsname in sys.argv[1:] or M["datasets"]:
        fit(dsname)
