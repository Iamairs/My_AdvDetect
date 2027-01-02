"""Normal-only local spatial covariance, with matched noise reference populations."""
import sys
import yaml
from score102 import (A, DEV, HERE, OUT, P, Source, base, check, digest, hash_array, np,
                      paced, read, setup, torch, write, locked, restore, F)
from nuisance102 import Q, LEVEL
from color102 import C, unit, norm

S = yaml.safe_load((HERE/"spatial.yaml").read_text(encoding="utf-8"))


def signature(ds):
    return dict(code=digest(HERE/"spatial102.py"), config=digest(HERE/"spatial.yaml"),
                noise=digest(HERE/"nuisance.yaml"), metric=digest(HERE/"color102.py"),
                reference=digest(HERE/"color.yaml"), prior=digest(OUT/ds/"lock.json"))


def gram(z, lag):
    # Non-wraparound pairs at each spatial displacement, using all RGB products.
    n, c, h, w = z.shape
    a = z-z.mean((2, 3), keepdim=True)
    scale = (a.square().mean((2, 3), keepdim=True)+1.e-8).sqrt()
    x = a/scale
    terms = []
    if c > 1:
        i, j = torch.triu_indices(c, c, offset=1, device=z.device)
        terms.append((x[:, i]*x[:, j]).mean((2, 3)))
    for u in range(lag+1):
        for v in range(1 if u == 0 else -lag, lag+1):
            p = x[:, :, :h-u, max(0, -v):w-max(0, v)].flatten(2)
            q = x[:, :, u:, max(0, v):w-max(0, -v)].flatten(2)
            terms.append(((p @ q.transpose(1, 2))/p.size(2)).flatten(1))
    return torch.cat(terms, 1), scale.log().flatten(1)


@torch.inference_mode()
def features(model, x):
    n, c, h, w = x.shape
    shifts = torch.cat([x.roll((-i, -j), (-2, -1)) for i in (0, 1) for j in (0, 1)])
    ctx, d = model.extract(shifts)
    mu, sd = model(ctx)
    r = torch.asinh((d-mu)/sd)
    raw = torch.asinh(d/model.unit)

    def dense(v):
        # Remove artificial last row and column where rolling crossed an image boundary.
        t = v.reshape(2, 2, n, c, h//2, w//2)
        return t.permute(2, 3, 4, 0, 5, 1).reshape(n, c, h, w)[:, :, :-1, :-1]
    a = dense(r)
    lag = S["max_lag"]
    g, strength = gram(a, lag)
    obs = dict(dense=torch.cat([g, strength], 1), spatial_only=g,
               raw=torch.cat(gram(dense(raw), lag), 1),
               sparse=torch.cat(gram(r[:n], lag), 1),
               site=torch.cat([g[:, :c*(c-1)//2], strength], 1))
    if c > 1:
        obs["mono"] = torch.cat(gram(a[:, :1], lag), 1)
    return obs


def reference(src, model, x, j, gen):
    if j:
        z = torch.rand((len(x), 1, 1, 1), device=DEV, generator=gen)
        rms = LEVEL[j]+(2*z-1)*C["jitter"]
        if j > len(Q["std"]):
            v = (torch.rand(x.shape, device=DEV, generator=gen)-.5)*np.sqrt(12.)
        else:
            v = torch.randn(x.shape, device=DEV, generator=gen)
        x = (x+v*rms/A["grid"]).clamp(0, 1)
    rows = []
    for b in x.split(S["batch"][src.ds]):
        with paced(src.pace):
            rows.append(features(model, b))
    return {k: torch.cat([v[k] for v in rows]).cpu().double() for k in rows[0]}


def estimate(data, ds):
    fit, val = data.split([S["train"][ds], S["reference"][ds]], 1)
    center = fit.mean(1)
    x = fit-center[:, None]
    cov = x.transpose(1, 2) @ x/(x.size(1)-1)
    sd2 = cov.diagonal(dim1=1, dim2=2).clamp_min(1.e-12)
    reg = cov+torch.diag_embed(S["ridge"]*sd2)
    precision = torch.from_numpy(np.linalg.inv(reg.numpy()))
    err = (reg @ precision - torch.eye(reg.size(-1))).abs().max().item()
    check(err < 1.e-6, "precision identity")
    mid, spread = unit(norm(val, center, precision))
    return center, precision, mid, spread


def project(src, model, x, params):
    feats = reference(src, model, torch.from_numpy(x).to(DEV), 0, None)
    result = {}
    for k, f in feats.items():
        center, precision, mid, spread = params[k]
        z = (norm(f[None], center, precision)-mid[:, None])/spread[:, None]
        result[k] = z.amin(0).numpy()
        if k == "dense":
            result["clean_reference"] = z[0].numpy()
    return list(result), np.column_stack(list(result.values()))


def fit(ds):
    src = Source(ds)
    locked(src)
    path = OUT/ds/"spatial"
    path.mkdir(exist_ok=True)
    if (path/"lock.json").exists():
        load(src)
        return
    sig = signature(ds)
    model = restore(src)
    train = torch.from_numpy(src.images("fit")[0]).to(DEV)
    rng = torch.Generator(device=DEV).manual_seed(S["seed"])
    count = S["train"][ds]+S["reference"][ds]
    ix = torch.randperm(len(train), device=DEV, generator=rng)[:count]
    ref = []
    for i in range(len(LEVEL)):
        ref.append(reference(src, model, train[ix], i, rng))
        if i % 6 == 0:
            print(ds, "normal references", i+1, flush=True)
    params = {k: estimate(torch.stack([r[k] for r in ref]), ds) for k in ref[0]}
    torch.save(params, path/"params.pt")
    x, meta = src.images("cal17")
    names, values = project(src, model, x, params)
    np.savez_compressed(path/"cal.npz", values=values, **meta)
    check(sig == signature(ds) and np.isfinite(values).all(), "seal")
    write(path/"lock.json", dict(code=sig, params=digest(path/"params.pt"), sample=hash_array(ix.cpu().numpy()),
          cal=digest(path/"cal.npz"), names=names, cuts=base.cuts(values, True).tolist(),
          peak=src.pace.maximum))
    print(ds, "locked", digest(path/"lock.json"), flush=True)


def load(src):
    locked(src)
    path = OUT/src.ds/"spatial"
    m = read(path/"lock.json")
    check(m["code"] == signature(src.ds) and m["params"] == digest(path/"params.pt")
          and m["cal"] == digest(path/"cal.npz"), "spatial fit")
    with np.load(path/"cal.npz") as cal:
        np.testing.assert_array_equal(cal["ids"], src.ids["cal17"])
        np.testing.assert_array_equal(base.cuts(cal["values"], True), m["cuts"])
    return m, torch.load(path/"params.pt", weights_only=True, map_location="cpu")


if __name__ == "__main__":
    setup()
    for ds in sys.argv[1:] or S["datasets"]:
        fit(ds)
