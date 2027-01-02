"""Compare local resampling responses to the distribution of ordinary sensor changes."""
import sys
import yaml
from detail102 import (A, DEV, HERE, OUT, P, Source, base, check, digest, hash_array, np,
                       paced, read, setup, torch, write)
from score102 import TARGET, locked
from sample88 import get
from fit88 import Detector, validate
from nuisance102 import Q, N, noise

S = yaml.safe_load((HERE/"response.yaml").read_text(encoding="utf-8"))


def signature(ds):
    return dict(code=digest(HERE/"response102.py"), spec=digest(HERE/"response.yaml"),
                ref=digest(HERE/"nuisance102.py"), noise=digest(HERE/"nuisance.yaml"),
                lock=digest(OUT/ds/"lock.json"))


class Responses:
    def __init__(self, src):
        self.src = src
        sampler, sha = get(src)
        validate(src, TARGET, sha)
        self.det = Detector(src, TARGET, sampler)
        self.det.restore(base.OUT/src.ds/TARGET)
        self.taps = {}
        self.hooks = []
        for k in S["stages"]:
            layer = self.det.model.backbone.get_submodule(k)
            self.hooks.append(layer.register_forward_hook(self.record(k)))

    def record(self, k):
        def save(layer, inputs, y):
            self.taps[k] = y
        return save

    @torch.inference_mode()
    def batch(self, x):
        v = self.det.sampler(x)[:, :S["views"]]
        images = torch.cat((x[:, None], v), 1)
        stat, response = [], []
        self.det.forward(images.flatten(0, 1))
        changes = {}
        for k in S["stages"]:
            f = self.taps[k].view(len(x), len(v[0])+1, *self.taps[k].shape[1:])
            base_map = f[:, 0]
            delta = base_map-f[:, 1:].mean(1)
            stat.append(base_map.mean((2, 3)))
            rms = delta.square().mean((2, 3)).sqrt()
            changes["change_"+k] = rms
            response.append(rms)
        self.taps.clear()
        return dict(profile=torch.cat(response, 1), static=torch.cat(stat, 1), **changes)

    def run(self, x):
        items = []
        for b in x.split(S["batch"][self.src.ds]):
            with paced(self.src.pace):
                obs = self.batch(b)
                items.append({k: v.cpu().double() for k, v in obs.items()})
        return {k: torch.cat([v[k] for v in items]) for k in items[0]}


def estimate(x):
    v = x.numpy()
    mu = v.mean(0)
    sd = v.std(0, ddof=1).clip(min=1.e-8)
    z = (v-mu)/sd
    cov = z.T @ z / (len(z)-1)+S["ridge"]*np.eye(z.shape[1])
    inv = np.linalg.inv(cov)
    check(np.abs(cov @ inv-np.eye(len(mu))).max() < 1.e-6, "covariance inverse")
    return dict(mu=mu, sd=sd, inv=inv)


def score(obs, params):
    scores = {}
    for k, p in params.items():
        z = (obs[k.removesuffix("_clean")].numpy()-p["mu"])/p["sd"]
        scores[k] = ((z @ p["inv"])*z).mean(1)
    return list(scores), np.column_stack(list(scores.values()))


def fit(ds):
    path = OUT/ds/"response"
    path.mkdir(exist_ok=True)
    src = Source(ds)
    locked(src)
    if (path/"lock.json").exists():
        load(src)
        return
    sig = signature(ds)
    model = Responses(src)
    gen = torch.Generator(device=DEV).manual_seed(S["seed"])
    tr = torch.from_numpy(src.images("fit")[0]).to(DEV)
    ix = torch.randperm(len(tr), device=DEV, generator=gen)[:S["fit"][ds]]
    x = tr[ix]
    y = torch.randint(1, N, (len(x),), generator=gen, device=DEV)
    ordinary = noise(x, y, gen)
    f, aug = model.run(x), model.run(ordinary)
    params = {k: estimate(torch.cat((v, aug[k]))) for k, v in f.items()}
    for k in ("profile", "static"):
        params[k+"_clean"] = estimate(f[k])
    np.savez_compressed(path/"params.npz", **{k+"__"+field: p for k, item in params.items()
                                           for field, p in item.items()})
    cal, meta = src.images("cal17")
    names, values = score(model.run(torch.from_numpy(cal).to(DEV)), params)
    np.savez_compressed(path/"cal.npz", values=values, **meta)
    check(sig == signature(ds) and np.isfinite(values).all(), "freeze")
    write(path/"lock.json", dict(code=sig, names=names, cuts=base.cuts(values, True).tolist(),
          params=digest(path/"params.npz"), cal=digest(path/"cal.npz"), train=hash_array(ix.cpu().numpy()),
          n=len(x), seed=S["seed"], peak=src.pace.maximum))
    print(ds, "locked", digest(path/"lock.json"), flush=True)


def load(src):
    locked(src)
    path = OUT/src.ds/"response"
    stamp = read(path/"lock.json")
    check(stamp["code"] == signature(src.ds) and stamp["params"] == digest(path/"params.npz")
          and stamp["cal"] == digest(path/"cal.npz"), "profile")
    with np.load(path/"params.npz") as f:
        params = {k: {field: f[k+"__"+field] for field in ("mu", "sd", "inv")} for k in stamp["names"]}
    with np.load(path/"cal.npz") as f:
        np.testing.assert_array_equal(base.cuts(f["values"], True), stamp["cuts"])
        np.testing.assert_array_equal(f["ids"], src.ids["cal17"])
    return stamp, params


if __name__ == "__main__":
    setup()
    for ds in sys.argv[1:] or S["datasets"]:
        fit(ds)
