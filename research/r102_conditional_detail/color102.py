"""Local chromatic contrast distributions. No attack label enters this module."""
import sys
import yaml
from nuisance102 import Q, LEVEL
from score102 import (A, DEV, HERE, OUT, P, TARGET, Source, Study, base, check, digest, hash_array, np,
                      paced, read, setup, torch, write, locked, sample, F)
from sample88 import checker

C = yaml.safe_load((HERE/"color.yaml").read_text(encoding="utf-8"))
check(C["reference_draws"] == A["draws"] == base.A["draws"], "draw count")


def signature(ds):
    return dict(code=digest(HERE/"color102.py"), config=digest(HERE/"color.yaml"),
                nuisance=digest(HERE/"nuisance.yaml"), prior=digest(OUT/ds/"lock.json"))


def fourier(x):
    # 3 chromatic differences × 3 spatial directions × 5 frequencies.
    c = (x-x.roll(1, 1))*(A["grid"]/np.sqrt(2.))
    dx = c[..., 1:]-c[..., :-1]
    dy = c[:, :, 1:]-c[:, :, :-1]
    d = (dx[:, :, 1:]-dx[:, :, :-1])/2
    f, second = [], []
    for v in (dx/np.sqrt(2.), dy/np.sqrt(2.), d):
        f.extend((u*v).cos().mean((2, 3)) for u in C["omega"])
        second.append(v.square().mean((2, 3)))
    return torch.cat(f, 1), torch.cat(second, 1)


def midpoint(x):
    n, c, h, w = x.shape
    p = F.pixel_unshuffle(x, 2).view(n, c, 4, h//2, w//2)
    a, b, d, e = p.unbind(2)
    lo = -torch.minimum(torch.minimum(a, e), 1-torch.maximum(b, d))
    hi = torch.minimum(torch.minimum(b, d), 1-torch.maximum(a, e))
    step = (-(a-b-d+e)/4).clamp(min=lo, max=hi)*checker(x)
    sign = x.new_tensor([1, -1, -1, 1])[None, None, :, None, None]
    return F.pixel_shuffle((p+step[:, :, None]*sign).flatten(1, 2), 2).clamp(0., 1.)


@torch.inference_mode()
def features(study, x):
    def expected(views):
        f, _ = fourier(views.flatten(0, 1))
        return f.view(len(x), views.size(1), -1).mean(1)
    f, sq = fourier(x)
    ref = study.det.sampler(x)
    new = sample(study.net, x, study.noise)[0]
    return dict(resampled=f-expected(ref), original=f, midpoint=f-fourier(midpoint(x))[0],
                second=sq, recolored=f-expected(new))


def reference(study, x, level, gen):
    if level:
        rms = torch.rand((len(x), 1, 1, 1), device=DEV, generator=gen)
        rms = LEVEL[level]+(2*rms-1)*C["jitter"]
        if level > len(Q["std"]):
            v = (torch.rand(x.shape, device=DEV, generator=gen)-.5)*np.sqrt(12.)
        else:
            v = torch.randn(x.shape, device=DEV, generator=gen)
        x = (x+v*rms/A["grid"]).clamp(0., 1.)
    out = []
    for b in x.split(C["batch"]):
        with paced(study.src.pace):
            out.append(features(study, b))
    return {k: torch.cat([f[k] for f in out]).cpu().double() for k in out[0]}


def unit(x):
    # Standardize log distance by the median and 95th percentile on ordinary reference images.
    mid, high = torch.quantile(x, x.new_tensor([.5, C["percentile"]]), dim=-1)
    check(bool((high > mid).all()), "distance range")
    return mid, high-mid


def norm(x, center, precision):
    d = x-center[:, None]
    return ((d @ precision)*d).sum(2).clamp_min(1.e-20).log()


def estimate(data):
    train, valid = data.split([C["train"], C["reference"]], 1)
    center = train.mean(1)
    residual = train-center[:, None]
    cov = residual.transpose(1, 2) @ residual/(len(train[0])-1)
    reg = C["ridge"] * cov.diagonal(dim1=1, dim2=2).clamp_min(1.e-16)
    precision = torch.linalg.inv(cov+torch.diag_embed(reg))
    mid, spread = unit(norm(valid, center, precision))
    return center, precision, mid, spread


def project(study, x, params):
    feats = reference(study, torch.from_numpy(x).to(DEV), 0, None)
    result = {}
    for k, f in feats.items():
        center, precision, mid, spread = params[k]
        z = (norm(f[None], center, precision)-mid[:, None])/spread[:, None]
        result[k] = z.amin(0).numpy()
    return result


def combine(result, md, scale):
    ans = result.copy()
    y = (np.log(np.maximum(md.astype(float), 1.e-20))-scale[0])/scale[1]
    ans["joint_test"] = np.maximum(y, result["resampled"])
    ans["feature_only"] = y
    return list(ans), np.column_stack(list(ans.values()))


def fit(ds):
    src = Source(ds)
    locked(src)
    path = OUT/ds/"color"
    path.mkdir(exist_ok=True)
    if (path/"lock.json").exists():
        load(src)
        return
    sig = signature(ds)
    study = Study(src)
    train = torch.from_numpy(src.images("fit")[0]).to(DEV)
    rng = torch.Generator(device=DEV).manual_seed(C["seed"])
    count = C["train"]+C["reference"]
    ix = torch.randperm(len(train), device=DEV, generator=rng)[:count]
    rows = []
    for i in range(len(LEVEL)):
        rows.append(reference(study, train[ix], i, rng))
        if i % 6 == 0:
            print(ds, "ordinary groups", i+1, flush=True)
    params = {k: estimate(torch.stack([r[k] for r in rows])) for k in rows[0]}
    # Use the selection split, independent of calibration, to scale the frozen r088 readout.
    pool = np.setdiff1d(src.data["selection"].indices, src.ids["dev"])
    ids = np.random.default_rng(C["seed"]).choice(pool, C["development"], replace=False)
    check(not set(ids).intersection(np.concatenate([src.ids[k] for k in ("fit", "dev", "cal17")])), "split")
    dev = np.ascontiguousarray(src.train.data[ids].transpose(0, 3, 1, 2), dtype=np.float32)/255.
    md = study.det.run(dev)["values"][:, 0]
    scale = [float(x) for x in unit(torch.from_numpy(md).double().clamp_min(1.e-20).log())]
    torch.save(dict(params=params, scale=scale), path/"params.pt")
    x, info = src.images("cal17")
    data = project(study, x, params)
    with np.load(base.OUT/ds/TARGET/"cal.npz") as cal:
        np.testing.assert_array_equal(info["ids"], cal["ids"])
        names, values = combine(data, cal["values"][:, 0], scale)
    np.savez_compressed(path/"cal.npz", values=values, **info)
    check(sig == signature(ds) and np.isfinite(values).all(), "seal")
    write(path/"lock.json", dict(code=sig, params=digest(path/"params.pt"), fit=hash_array(ix.cpu().numpy()),
          dev=hash_array(ids), scale=scale, cal=digest(path/"cal.npz"), names=names,
          cuts=base.cuts(values, True).tolist(), peak=src.pace.maximum))
    print(ds, "locked", digest(path/"lock.json"), flush=True)


def load(src):
    locked(src)
    path = OUT/src.ds/"color"
    record = read(path/"lock.json")
    check(record["code"] == signature(src.ds) and record["params"] == digest(path/"params.pt")
          and record["cal"] == digest(path/"cal.npz"), "color fit")
    with np.load(path/"cal.npz") as cal:
        np.testing.assert_array_equal(cal["ids"], src.ids["cal17"])
        np.testing.assert_array_equal(base.cuts(cal["values"], True), record["cuts"])
    return record, torch.load(path/"params.pt", weights_only=True, map_location="cpu")


if __name__ == "__main__":
    setup()
    for ds in sys.argv[1:] or C["datasets"]:
        fit(ds)
