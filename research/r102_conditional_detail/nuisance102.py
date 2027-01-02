"""Can the neighborhood of a conditional residual be explained by ordinary image noise?"""
import sys
import yaml
from detail102 import (A, DEV, HERE, OUT, P, Block, Source, base, check, digest, hash_array, nn, np,
                       paced, read, restore, setup, signature, split, torch, transform, write, F)
from score102 import locked

Q = yaml.safe_load((HERE/"nuisance.yaml").read_text(encoding="utf-8"))
LEVEL = [0] + Q["std"] * len(Q["families"])
N = len(LEVEL)
check(Q["families"] == ["gaussian", "uniform"], "noise dictionary")


def bind(ds):
    return dict(detail=signature(), prior=digest(OUT/ds/"lock.json"),
                spec=digest(HERE/"nuisance.yaml"), model=digest(HERE/"nuisance102.py"))


def noise(x, labels, gen):
    scale = x.new_tensor(LEVEL)[labels, None, None, None]/A["grid"]
    white = torch.randn(x.shape, generator=gen, device=DEV)
    bounded = (torch.rand(x.shape, generator=gen, device=DEV)-.5)*np.sqrt(12.)
    v = torch.where((labels > len(Q["std"]))[:, None, None, None], bounded, white)
    return (x+scale*v).clamp(0., 1.)


@torch.no_grad()
def residuals(net, x):
    ctx, d = net.extract(x)
    mu, scale = net(ctx)
    return dict(conditional=torch.asinh((d-mu)/scale), haar=torch.asinh(d/net.unit))


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = Q["width"]
        self.local = nn.Sequential(nn.Conv2d(c, w, 3, padding=1), Block(w), Block(w),
                                   nn.SiLU(), nn.Conv2d(w, w, 3, padding=1), nn.SiLU())
        self.head = nn.Linear(w, N)

    def forward(self, z):
        return self.local(z).mean((2, 3))


def corr(z):
    # Co-occurrence of signed residuals (unscaled second moments).
    c = z.size(1)
    def gram(a, b):
        x, y = a.flatten(2), b.flatten(2)
        return (x @ y.transpose(1, 2))/x.size(-1)
    i, j = torch.triu_indices(c, c, device=z.device)
    parts = [gram(z, z)[:, i, j]]
    for a, b in [(z[:, :, 1:], z[:, :, :-1]), (z[..., 1:], z[..., :-1]),
                 (z[:, :, 1:, 1:], z[:, :, :-1, :-1]), (z[:, :, 1:, :-1], z[:, :, :-1, 1:])]:
        parts.append(gram(a, b).flatten(1))
    return torch.cat(parts, 1)


def encoders(net):
    return nn.ModuleDict({k: Encoder(net.c) for k in Q["input"]}).to(DEV)


@torch.inference_mode()
def descriptors(net, enc, x):
    ans = {}
    for k, z in residuals(net, x).items():
        ans[k+"_net"] = enc[k](z)
        ans[k+"_corr"] = corr(z)
    return ans


def fit_distribution(f):
    # Equal normal sample counts per noise state. Whitening is specific to that state.
    x = f.double().reshape(N, -1, f.size(1))
    mu = x.mean(1)
    dev = x-mu[:, None]
    cov = dev.transpose(1, 2) @ dev / (x.size(1)-1)
    sd = cov.diagonal(dim1=1, dim2=2).clamp_min(1.e-14).sqrt()
    standardized = cov/(sd[:, :, None]*sd[:, None, :])
    prec = torch.linalg.inv(standardized + Q["ridge"]*torch.eye(f.size(1), device=f.device))
    precision = prec/(sd[:, :, None]*sd[:, None, :])
    dist = ((dev @ precision)*dev).sum(2)
    # Normalize each cloud by its own typical distance before taking the minimum.
    return dict(center=mu, precision=precision, typical=dist.median(1).values.clamp_min(1.e-10))


def measure(x, p):
    dev = x.double()[None]-p["center"][:, None]
    d = ((dev @ p["precision"])*dev).sum(2)/p["typical"][:, None]
    return d.min(0).values, d[0]


def fit(src):
    ds = src.ds
    path = OUT/ds/"noise"
    path.mkdir(exist_ok=True)
    locked(src)
    if (path/"fit.json").exists():
        restore_state(src)
        return
    code = bind(ds)
    torch.manual_seed(Q["seed"])
    rng = torch.Generator(device=DEV).manual_seed(Q["seed"])
    x, val = [torch.from_numpy(src.images(k)[0]).to(DEV) for k in ("fit", "dev")]
    model = restore(src)
    batch = Q["batch"][ds]
    enc = encoders(model)
    opt = torch.optim.AdamW(enc.parameters(), lr=Q["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, Q["epochs"])
    # Repeated validation noise is never used in density estimation or calibration.
    vy = torch.arange(len(val), device=DEV) % N
    vx = noise(val, vy, rng)
    best, saved, trace = {}, {}, []
    for epoch in range(1, Q["epochs"]+1):
        enc.train()
        for idx in torch.randperm(len(x), generator=rng, device=DEV).split(batch):
            with paced(src.pace):
                y = torch.randint(N, (len(idx),), generator=rng, device=DEV)
                z = residuals(model, noise(x[idx], y, rng))
                opt.zero_grad(set_to_none=True)
                loss = sum(F.cross_entropy(layer.head(layer(z[k])), y) for k, layer in enc.items())
                loss.backward()
                nn.utils.clip_grad_norm_(enc.parameters(), 5., error_if_nonfinite=True)
                opt.step()
        schedule.step()
        enc.eval()
        with torch.no_grad():
            scores = {k: [] for k in enc}
            for a in vx.split(batch):
                z = residuals(model, a)
                for k, layer in enc.items():
                    scores[k].append(layer.head(layer(z[k])))
            for k in enc:
                out = torch.cat(scores[k])
                value = F.cross_entropy(out, vy).item()
                check(np.isfinite(value), "validation")
                trace.append(dict(epoch=epoch, method=k, loss=value, correct=int((out.argmax(1)==vy).sum())))
                if k not in best or value < best[k]["loss"]:
                    best[k] = trace[-1]
                    saved[k] = {t: v.detach().cpu().clone() for t, v in enc[k].state_dict().items()}
        print(ds, "noise", epoch, *[round(r["loss"], 4) for r in trace[-len(enc):]], flush=True)
    for k in enc:
        enc[k].load_state_dict(saved[k])
    count = Q["stats_per_class"][ds]
    rows = torch.randperm(len(x), generator=rng, device=DEV)[:count]
    features = []
    for j in range(N):
        for ii in rows.split(batch):
            with paced(src.pace):
                augmented = noise(x[ii], torch.full_like(ii, j), rng)
                features.append(descriptors(model, enc, augmented))
    pars = {k: fit_distribution(torch.cat([f[k] for f in features]).cpu()) for k in features[0]}
    torch.save(dict(enc=saved, stats=pars), path/"model.pt")
    check(code == bind(ds), "settings")
    write(path/"fit.json", dict(code=code, sha=digest(path/"model.pt"), best=best, trace=trace,
          count=count, groups=N, sample=hash_array(rows.cpu().numpy()), peak=src.pace.maximum,
          weights=sum(p.numel() for p in enc["conditional"].parameters())))
    print(ds, "selected", best, flush=True)


def restore_state(src):
    path = OUT/src.ds/"noise"
    meta = read(path/"fit.json")
    check(meta["code"] == bind(src.ds) and meta["sha"] == digest(path/"model.pt"), "fit")
    stored = torch.load(path/"model.pt", map_location="cpu", weights_only=True)
    model = restore(src)
    enc = encoders(model)
    for k in enc:
        enc[k].load_state_dict(stored["enc"][k])
    return model, enc.eval().requires_grad_(False), stored["stats"]


@torch.inference_mode()
def compute(src, state, x):
    model, enc, stats = state
    features = []
    for b in torch.from_numpy(x).split(Q["batch"][src.ds]):
        with paced(src.pace):
            features.append(descriptors(model, enc, b.to(DEV)))
    scores = {}
    for k, p in stats.items():
        f = torch.cat([r[k] for r in features]).cpu()
        scores[k], scores[k+"_clean"] = measure(f, p)
    vals = torch.stack(list(scores.values()), 1).numpy()
    check(np.isfinite(vals).all(), "scores")
    return list(scores), vals


def seal(src):
    path = OUT/src.ds/"noise"
    x, meta = src.images("cal17")
    state = restore_state(src)
    names, values = compute(src, state, x)
    cut = base.cuts(values, True)
    if not (path/"lock.json").exists():
        np.savez_compressed(path/"cal.npz", **meta, values=values)
        write(path/"lock.json", dict(code=bind(src.ds), fit=digest(path/"fit.json"),
              cal=digest(path/"cal.npz"), names=names, cuts=cut.tolist()))
    record = read(path/"lock.json")
    check(record["cal"] == digest(path/"cal.npz") and record["fit"] == digest(path/"fit.json")
          and record["code"] == bind(src.ds) and record["names"] == names, "lock")
    np.testing.assert_allclose(cut, record["cuts"], rtol=1.e-6)
    print(src.ds, "sealed", digest(path/"lock.json"), flush=True)


if __name__ == "__main__":
    setup()
    for dataset in sys.argv[1:] or P["datasets"]:
        source = Source(dataset)
        fit(source)
        seal(source)
