"""A self-supervised test of spatial and channel dependence, fitted on normal images."""
import sys
import yaml
from detail102 import (DEV, HERE, OUT, P, Source, base, check, digest, hash_array, nn, np, paced,
                       read, restore, setup, torch, write, F)
from score102 import TARGET, locked
from fit88 import Detector, get, validate

D = yaml.safe_load((HERE/"depend.yaml").read_text(encoding="utf-8"))
TYPES = D["types"]


def signature(ds):
    return dict(code=digest(HERE/"depend102.py"), config=digest(HERE/"depend.yaml"),
                lock=digest(OUT/ds/"lock.json"))


def paired(x, g):
    n, c, h, w = x.shape
    k, r = D["filter_size"], D["train_crop"]
    def rand(*size):
        return torch.rand(size, device=DEV, generator=g)
    def normal(*size):
        return torch.randn(size, device=DEV, generator=g)
    if w > r:
        y, z = (rand(2, n, 1, 1)*(w-r+1)).long()
        ii = torch.arange(n, device=DEV)[:, None, None]
        u = torch.arange(r, device=DEV)
        x = x.permute(0, 2, 3, 1)[ii, y+u[:, None], z+u].permute(0, 3, 1, 2)
    check(x.shape == (n, c, r, r), "crop")
    mask = rand(n, 1, 1, 1)
    b = torch.where(mask < .5, normal(*x.shape), (rand(*x.shape)-.5)*np.sqrt(12.))
    def rms(t):
        return t.square().mean((2, 3), keepdim=True).clamp_min(1.e-10).sqrt()
    def unit(t):
        return t/rms(t)
    filt = normal(n, 1, k, k)
    filt[:, :, k//2, k//2] = 0
    filt = filt.repeat_interleave(c, 0)
    spatial = F.conv2d(F.pad(b.reshape(1, n*c, r, r), [k//2]*4, mode="circular"),
                       filt, groups=n*c).view_as(x)
    if c > 1:
        mat = normal(n, c, c)*(1.-torch.eye(c, device=DEV))
        mix = (mat @ b.flatten(2)).view_as(x)
        spatial = torch.where(rand(n, 1, 1, 1) < .5, spatial, mix)
    lo, hi = D["coupling"]
    a = lo+(hi-lo)*rand(n, 1, 1, 1)
    sd = (D["min_rms_255"]+rand(n, 1, 1, 1)*(D["max_rms_255"]-D["min_rms_255"]))/255
    independent = unit(b)*sd
    correlated = unit(unit(b)+a*unit(spatial))*sd
    # One independent, one filtered and one untouched version per natural crop.
    t = torch.cat([x+independent, x+correlated, x]).clamp(0., 1.)
    label = x.new_tensor([0., 1., 0.]).repeat_interleave(n)
    return t, label


@torch.no_grad()
def channels(net, x):
    ctx, diag = net.extract(x)
    mu, sd = net(ctx)
    err = torch.asinh((diag-mu)/sd)
    high = x-F.avg_pool2d(x, 3, 1, padding=1, count_include_pad=False)
    hp = F.pixel_unshuffle(torch.asinh(high*255./4), 2)
    return dict(both=torch.cat([hp, err], 1),
                highpass=torch.cat([hp, torch.zeros_like(err)], 1),
                detail=torch.cat([torch.zeros_like(hp), err], 1))


class Depend(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = D["channels"]
        self.net = nn.Sequential(nn.Conv2d(c*5, w, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(w, w, 1))
        self.readout = nn.Sequential(nn.Linear(w*w, w), nn.SiLU(), nn.Linear(w, 1))

    def forward(self, x):
        y = self.net(x).flatten(2)
        y = y-y.mean(2, keepdim=True)
        y = F.normalize(y, dim=2, eps=1.e-6)
        gram = y @ y.transpose(1, 2)
        return self.readout(gram.flatten(1)).flatten()


def models(net):
    return nn.ModuleDict({k: Depend(net.c) for k in TYPES}).to(DEV)


def development(src):
    ds = src.ds
    if ds == "mstar":
        return src.images("dev")[0]
    pool = np.setdiff1d(src.data["selection"].indices, src.ids["dev"])
    ids = np.random.default_rng(D["seed"]).choice(pool, D["dev"][ds], replace=False)
    check(not set(ids).intersection(np.concatenate([src.ids[k] for k in ("fit", "cal17")])), "split")
    return np.ascontiguousarray(src.train.data[ids].transpose(0, 3, 1, 2), dtype=np.float32)/255.


def train(src):
    ds = src.ds
    path = OUT/ds/"depend"
    path.mkdir(exist_ok=True)
    locked(src)
    if (path/"fit.json").exists():
        return
    sig = signature(ds)
    torch.manual_seed(D["seed"])
    g = torch.Generator(device=DEV).manual_seed(D["seed"])
    x = torch.from_numpy(src.images("fit")[0]).to(DEV)
    v = torch.from_numpy(development(src)).to(DEV)
    net = restore(src)
    enc = models(net)
    bs = D["batch"]["cifar10"]
    opt = torch.optim.AdamW(enc.parameters(), lr=D["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, D["epochs"])
    vx, vy = paired(v, g)
    val = channels(net, vx)
    best, snapshots, trace = {}, {}, []
    for epoch in range(D["epochs"]):
        enc.train()
        indices = torch.randperm(len(x), device=DEV, generator=g)
        # The MSTAR sensor provides many local views per original; use one crop per example.
        for idx in indices.split(bs):
            with paced(src.pace):
                tx, ty = paired(x[idx], g)
                data = channels(net, tx)
                opt.zero_grad(set_to_none=True)
                losses = torch.stack([F.binary_cross_entropy_with_logits(model(data[k]), ty)
                                      for k, model in enc.items()])
                losses.sum().backward()
                nn.utils.clip_grad_norm_(enc.parameters(), 5., error_if_nonfinite=True)
                opt.step()
        sch.step()
        enc.eval()
        with torch.no_grad():
            for k, model in enc.items():
                out = torch.cat([model(b) for b in val[k].split(bs*3)])
                loss = F.binary_cross_entropy_with_logits(out, vy).item()
                check(np.isfinite(loss), "validation")
                trace.append(dict(epoch=epoch+1, method=k, loss=loss,
                                  accuracy=((out>0)==vy.bool()).float().mean().item()))
                if k not in best or loss < best[k]["loss"]:
                    best[k] = trace[-1]
                    snapshots[k] = {name: p.cpu().clone() for name, p in model.state_dict().items()}
        if (epoch+1) % 3 == 0:
            print(ds, epoch+1, [round(t["loss"], 4) for t in trace[-len(TYPES):]], flush=True)
    check(sig == signature(ds), "changed fit")
    torch.save(snapshots, path/"model.pt")
    write(path/"fit.json", dict(code=sig, sha=digest(path/"model.pt"), choices=best, trace=trace,
          params=sum(p.numel() for p in enc["both"].parameters()), fit=len(x), dev=len(v),
          peak=src.pace.maximum, dev_hash=hash_array(v.cpu().numpy())))


def restore_state(src):
    ds = src.ds
    path = OUT/ds/"depend"
    stamp = read(path/"fit.json")
    check(stamp["code"] == signature(ds) and stamp["sha"] == digest(path/"model.pt"), "model")
    params = torch.load(path/"model.pt", weights_only=True, map_location="cpu")
    net = restore(src)
    enc = models(net)
    for k in enc:
        enc[k].load_state_dict(params[k])
    return net, enc.eval().requires_grad_(False)


@torch.inference_mode()
def compute(src, state, x, md):
    net, enc = state
    rows = []
    for p in torch.from_numpy(x).split(D["batch"][src.ds]):
        with paced(src.pace):
            data = channels(net, p.to(DEV))
            rows.append(torch.stack([enc[k](data[k]) for k in TYPES], 1).cpu().numpy())
    return np.column_stack([np.concatenate(rows), np.log(md.astype(float).clip(min=1.e-16))])


def combine(values, median, scale):
    z = (values-median)/scale
    names = TYPES+["old_log"]+["union_"+k for k in TYPES]
    scores = np.column_stack([values, np.maximum(z[:, :-1], z[:, -1:])])
    check(np.isfinite(scores).all(), "finite")
    return names, scores


def seal(src):
    ds = src.ds
    path = OUT/ds/"depend"
    if (path/"lock.json").exists():
        load(src)
        return
    state = restore_state(src)
    sampler, sha = get(src)
    validate(src, TARGET, sha)
    det = Detector(src, TARGET, sampler)
    det.restore(base.OUT/ds/TARGET)
    dev = development(src)
    values = compute(src, state, dev, det.run(dev)["values"][:, 0])
    med, top = np.quantile(values, [.5, D["percentile"]], axis=0)
    check((top > med).all(), "normal variation")
    x, meta = src.images("cal17")
    with np.load(base.OUT/ds/TARGET/"cal.npz") as cal:
        np.testing.assert_array_equal(cal["ids"], meta["ids"])
        raw = compute(src, state, x, cal["values"][:, 0])
    names, scores = combine(raw, med, top-med)
    np.savez_compressed(path/"cal.npz", **meta, values=scores)
    write(path/"lock.json", dict(code=signature(ds), names=names, fit=digest(path/"fit.json"),
          cal=digest(path/"cal.npz"), cuts=base.cuts(scores, True).tolist(),
          median=med.tolist(), scale=(top-med).tolist()))
    print(ds, "frozen", digest(path/"lock.json"), flush=True)


def load(src):
    locked(src)
    ds = src.ds
    path = OUT/ds/"depend"
    m = read(path/"lock.json")
    check(m["code"] == signature(ds) and m["fit"] == digest(path/"fit.json")
          and m["cal"] == digest(path/"cal.npz"), "depend lock")
    with np.load(path/"cal.npz") as cal:
        np.testing.assert_array_equal(cal["ids"], src.ids["cal17"])
        np.testing.assert_array_equal(base.cuts(cal["values"], True), m["cuts"])
    return m, restore_state(src)


if __name__ == "__main__":
    setup()
    for ds in sys.argv[1:] or D["datasets"]:
        src = Source(ds)
        train(src)
        seal(src)
