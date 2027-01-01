"""Normal images only. Freeze each feature distribution and cutoff before replay."""
import sys
import time

from common88 import (A, S, R, DEVICE, DATASETS, OUT, torch, np, check, paced, digest, read, write,
                      classify, scope, model_hash, setup, signature, Source, cuts, hash_array, check_x)
from sample88 import get


def names(ds, name):
    extra = [S["diagnostic"]] if "extra" in scope(ds)["targets"][name] else []
    return [S["primary"], *S["controls"], *extra]


def estimate(features, labels, k):
    x = features.astype(np.float64)
    mu, sd = x.mean(0), x.std(0, ddof=1)
    dead = sd < S["floor"]
    sd[dead] = 1.
    a = (x - mu) / sd
    centers = np.stack([a[labels == i].mean(0) for i in range(k)])
    r = a - centers[labels]
    cov = r.T @ r / (len(a) - k) + S["ridge"] * np.eye(x.shape[1])
    precision = np.linalg.inv(cov)
    check(np.isfinite(precision).all(), "invalid covariance")
    return dict(means=centers*sd+mu, sd=sd, precision=precision), int(dead.sum())


class Detector:
    def __init__(self, src, name, sampler):
        self.src, self.name, self.sampler = src, name, sampler
        self.names = names(src.ds, name)
        self.spec = src.spec["targets"][name]
        self.model = classify(src.ds, name, src)
        self.taps = taps = {}
        self.params = {}
        layer = self.model.backbone.get_submodule(self.spec["feature"])
        if self.spec.get("read_input"):
            layer.register_forward_pre_hook(lambda m, x: taps.update(h=x[0]))
        else:
            layer.register_forward_hook(lambda m, x, y: taps.update(h=y.mean((-2, -1))))
        if "extra" in self.spec:
            last = self.model.backbone.get_submodule(self.spec["extra"])
            last.register_forward_pre_hook(lambda m, x: taps.update(extra=x[0]))

    def forward(self, x):
        self.taps.clear()
        z = self.model(x)
        check(z.shape == (len(x), self.src.count), "classifier output")
        for key in ("h", "extra") if "extra" in self.spec else ("h",):
            width = self.spec["width" if key == "h" else "extra_width"]
            check(self.taps[key].shape == (len(x), width), key)
        return dict(z=z, **self.taps)

    @torch.inference_mode()
    def fit(self, images, keys, path):
        f = []
        for part in torch.from_numpy(images).split(R["max_forward"]):
            with paced(self.src.pace):
                f.append({k: v.cpu().numpy() for k, v in self.forward(part.to(DEVICE)).items()})
        features = {k: np.concatenate([v[k] for v in f]) for k in f[0]}
        pred = features.pop("z").argmax(1)
        labels = keys["label"]
        params, dead = {}, {}
        for key, x in features.items():
            par, dead[key] = estimate(x, labels, self.src.count)
            params.update({key+"_"+k: value for k, value in par.items()})
        np.savez(path / "params.npz", **params)
        return dict(dead=dead, correct=int((pred == labels).sum()), n=len(labels),
                    count=np.bincount(labels).tolist(), pixels=hash_array(images),
                    features={k: hash_array(v) for k, v in features.items()})

    def restore(self, path):
        with np.load(path / "params.npz", allow_pickle=False) as params:
            self.params = {k: torch.as_tensor(params[k], dtype=torch.float32, device=DEVICE) for k in params}

    def scores(self, h, cls, key):
        p = self.params
        means, sd, inv = (p[key+"_"+k] for k in ("means", "sd", "precision"))
        def diff(v):
            return v[:, 0]-v[:, 1:].mean(1)
        def md(d):
            return ((d @ inv) * d).mean(1)
        x = h-means[cls]
        primary = md(diff(x / sd))
        if key == "extra":
            return {S["diagnostic"]: primary}
        fixed = h-means[cls[:, :1]]
        return dict(within_md=primary, held_md=md(diff(fixed / sd)), centered=diff(x).square().mean(1),
                    raw=diff(h).square().mean(1), ordinary_md=md(x[:, 0] / sd))

    @torch.inference_mode()
    def batch(self, images):
        v = self.sampler(images)
        obs = torch.cat([images[:, None], v], 1)
        n, m = obs.shape[:2]
        out = [self.forward(t) for t in obs.flatten(0, 1).split(R["max_forward"])]
        feats = {k: torch.cat([e[k] for e in out]).view(n, m, -1) for k in out[0]}
        z = feats.pop("z")
        cls = z.argmax(2)
        top = z[:, 0].topk(2, dim=1).values
        result = dict(margin=top[:, 1]-top[:, 0])
        for k, h in feats.items():
            result.update(self.scores(h, cls, k))
        vals = torch.stack([result[k] for k in self.names], 1)
        rms = (v-images[:, None]).square().flatten(1).mean(1).sqrt()
        return {k: t.cpu().numpy() for k, t in dict(values=vals, views=cls, rms=rms).items()}

    def run(self, x):
        check_x(x, self.src.ds)
        chunks = []
        for part in torch.from_numpy(x).split(self.src.batch):
            with paced(self.src.pace):
                chunks.append(self.batch(part.to(DEVICE)))
        obs = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
        check(all(np.isfinite(t).all() for t in obs.values()), "invalid scores")
        stable = (obs["views"] == obs["views"][:, :1]).all(1)
        val = obs["values"]
        np.testing.assert_allclose(val[stable, 0], val[stable, self.names.index("held_md")], rtol=1e-5)
        check((val[:, 0] >= 0).all() and obs["views"].shape == (len(x), A["draws"]+1), "distance")
        return obs


def link(src, name, sampler_sha):
    return dict(code=signature("fit88.py"), source=src.identity, target=model_hash(src.ds, name),
                sampler=sampler_sha, names=names(src.ds, name))


def validate(src, name, sha):
    path = OUT / src.ds / name
    meta = read(path / "lock.json")
    check(meta["link"] == link(src, name, sha), path)
    for file, h in meta["files"].items():
        check(digest(path / file) == h, file)
    with np.load(path / "cal.npz", allow_pickle=False) as cal:
        np.testing.assert_array_equal(cuts(cal["values"], True), meta["cutoffs"])
        np.testing.assert_array_equal(cal["ids"], src.ids["cal17"])
    return meta


def calibrate(src):
    ds = src.ds
    sampler, sha = get(src)
    images, keys = src.images("fit")
    x, info = src.images("cal17")
    for name in src.spec["targets"]:
        path = OUT / ds / name
        path.mkdir(exist_ok=True, parents=True)
        if not (path / "lock.json").exists():
            print(ds, name, "fit", flush=True)
            t = time.perf_counter()
            det = Detector(src, name, sampler)
            fit = det.fit(images, keys, path)
            det.restore(path)
            obs = det.run(x)
            threshold = cuts(obs["values"], True)
            np.savez_compressed(path / "cal.npz", **info, **obs)
            files = {k: digest(path / k) for k in ("params.npz", "cal.npz")}
            write(path / "lock.json", dict(link=link(src, name, sha), files=files, fit=fit,
                  cutoffs=threshold.tolist(), alarms=(obs["values"] > threshold).sum(0).tolist(),
                  cal_pixels=hash_array(x), peak=src.pace.maximum, seconds=time.perf_counter()-t))
            del det
        meta = validate(src, name, sha)
        print(ds, name, "cal", meta["cutoffs"][0], "FP", meta["alarms"][0],
              "dead", meta["fit"]["dead"], "seconds", round(meta["seconds"], 1), flush=True)


def all_hashes():
    return {ds: {name: digest(OUT / ds / name / "lock.json") for name in scope(ds)["targets"]}
            for ds in DATASETS}


if __name__ == "__main__":
    setup()
    for dataset in sys.argv[1:] or DATASETS:
        calibrate(Source(dataset))
    if not sys.argv[1:]:
        lock = OUT / "frozen.json"
        state = dict(code=signature("fit88.py"), locks=all_hashes(), python=sys.version, numpy=np.__version__,
                     torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        if not lock.exists():
            write(lock, state)
        check(read(lock) == state, "frozen")
        print("all frozen", digest(lock), flush=True)
