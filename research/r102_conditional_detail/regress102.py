"""Regress first-stage responses on local changes of the same image."""
import sys
import yaml
from response102 import (Responses, S, DEV, HERE, OUT, P, TARGET, Source, base, check, digest, hash_array,
                         locked, np, noise, N, paced, read, setup, torch, write, signature as original)
from depend102 import development

M = yaml.safe_load((HERE/"regress.yaml").read_text(encoding="utf-8"))
KEYS = ["residual", "given_draw", "given_texture", "pixel_rms", "unconditional"]
def signature(ds):
    return dict(code=digest(HERE/"regress102.py"), config=digest(HERE/"regress.yaml"),
                base=original(ds), dev=digest(HERE/"depend102.py"), dev_spec=digest(HERE/"depend.yaml"))


class Probe(Responses):
    @torch.inference_mode()
    def extract(self, x):
        values = []
        for b in torch.from_numpy(x).split(S["batch"][self.src.ds]):
            with paced(self.src.pace):
                y = b.to(DEV)
                views = self.det.sampler(y)[:, :S["views"]]
                self.det.forward(torch.cat([y[:, None], views], 1).flatten(0, 1))
                h = self.taps[M["stage"]].unflatten(0, (len(y), 1+S["views"]))
                self.taps.clear()
                def rms(t):
                    return t.square().mean((-2, -1)).sqrt()
                delta = rms(h[:, 0]-h[:, 1:].mean(1))
                draw = rms(y-views.mean(1))
                spread = (views-y[:, None]).square().mean((1, 3, 4)).sqrt()
                texture = rms(y-torch.nn.functional.avg_pool2d(y, 3, 1, 1, count_include_pad=False))
                values.append(torch.cat([delta, draw, spread, texture], dim=1).cpu())
        return torch.cat(values).double().numpy()


def split(data, k):
    c = (data.shape[1]-64)//3
    h, v = data[:, :64], data[:, 64:]
    if k == "pixel_rms":
        return v, v[:, :0]
    j = {"residual": v, "given_draw": v[:, :2*c], "given_texture": v[:, 2*c:],
         "unconditional": v[:, :0]}
    return h, j[k]


def estimate(data, k):
    y, x = split(data, k)
    xm, xs = x.mean(0), x.std(0, ddof=1).clip(min=1.e-9)
    x = (x-xm)/xs
    w = np.linalg.solve(x.T@x + (len(x)-1)*M["ridge"]*np.eye(x.shape[1]), x.T@(y-y.mean(0)))
    resid = y-x@w
    mu, sd = resid.mean(0), resid.std(0, ddof=1).clip(min=1.e-8)
    z = (resid-mu)/sd
    cov = z.T@z/(len(x)-1)+M["ridge"]*np.eye(z.shape[1])
    inv = np.linalg.inv(cov)
    check(np.abs(cov@inv-np.eye(len(mu))).max() < 1.e-6, "covariance")
    return dict(mu=mu, sd=sd, inv=inv, w=w, xm=xm, xs=xs)


def score(data, params):
    cols = []
    for k in KEYS:
        p = params[k]
        y, x = split(data, k)
        r = y-((x-p["xm"])/p["xs"])@p["w"]
        z = (r-p["mu"])/p["sd"]
        cols.append(np.log(((z@p["inv"])*z).mean(1).clip(min=1.e-16)))
    return np.column_stack(cols)


def combine(v, md, median, scale):
    raw = np.column_stack([v, np.log(md.astype(float).clip(min=1.e-16))])
    z = (raw-median)/scale
    return np.column_stack([v, np.maximum(z[:, :-1], z[:, -1:])])


def fit(ds):
    src = Source(ds)
    path = OUT/ds/"regress"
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
    params = {k: estimate(data, k) for k in KEYS}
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
    with np.load(OUT/ds/"response"/"cal.npz") as f:
        j = orig["names"].index("change_"+M["stage"])
        np.testing.assert_allclose(np.exp(v[:, -1]), f["values"][:, j], rtol=1.e-4)
    np.savez_compressed(path/"cal.npz", **info, values=values)
    check(sig == signature(ds) and np.isfinite(values).all(), "freeze")
    names = KEYS+["joint_"+k for k in KEYS]
    write(path/"lock.json", dict(code=sig, names=names, params=digest(path/"params.npz"),
          median=median.tolist(), scale=scale.tolist(), n=len(x), dev=hash_array(dev),
          cuts=base.cuts(values, True).tolist(), cal=digest(path/"cal.npz")))
    print(ds, "frozen", digest(path/"lock.json"), flush=True)


def restore(src):
    path = OUT/src.ds/"regress"
    locked(src)
    s = read(path/"lock.json")
    check(s["code"] == signature(src.ds) and digest(path/"params.npz") == s["params"]
          and digest(path/"cal.npz") == s["cal"], "regress lock")
    with np.load(path/"cal.npz") as f:
        np.testing.assert_array_equal(f["ids"], src.ids["cal17"])
        np.testing.assert_array_equal(s["cuts"], base.cuts(f["values"], True))
    with np.load(path/"params.npz") as f:
        params = {k: {j: f[k+"__"+j] for j in ("mu", "sd", "inv", "xm", "xs", "w")} for k in KEYS}
    return s, Probe(src), params


if __name__ == "__main__":
    setup()
    for dsname in sys.argv[1:] or P["datasets"]:
        fit(dsname)
