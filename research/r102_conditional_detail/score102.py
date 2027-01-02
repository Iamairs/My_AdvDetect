"""Compute conditional deviations and reference changes on the same input."""
from detail102 import (A, DEV, HERE, OUT, P, Source, base, check, digest, hash_array, np,
                       paced, read, restore, setup, signature, split, torch, transform, write, F)
from sample88 import get, checker
from fit88 import Detector, validate
from evaluate88 import frozen

TARGET = P["receiver"]


def identity(src):
    folder = OUT/src.ds
    return dict(code=signature(), score=digest(HERE/"score102.py"), training=digest(folder/"fit.json"),
                source=src.identity, prior=frozen(), classifier=base.model_hash(src.ds, TARGET))


def avg(z):
    return z.flatten(1).mean(1)


def sample(net, x, noise):
    n, c, h, w = x.shape
    context, diag = net.extract(x)
    mean, scale = net(context)
    draws = mean[:, None] + scale[:, None]*noise
    diff = transform(net.q.T, (draws-diag[:, None]).flatten(0, 1))
    step = diff.reshape(n, -1, c, h//2, w//2)/(2*A["grid"])
    p = F.pixel_unshuffle(x, 2).view(n, c, 4, h//2, w//2)
    a, b, d, e = p.unbind(2)
    lo = -torch.minimum(torch.minimum(a, e), 1-torch.maximum(b, d))
    hi = torch.minimum(torch.minimum(b, d), 1-torch.maximum(a, e))
    step = step.clamp(min=lo[:, None], max=hi[:, None])
    step = ((step*A["grid"]).round()/A["grid"]).clamp(min=lo[:, None], max=hi[:, None])
    step = step * checker(x, A["parity"])
    vec = x.new_tensor([1., -1., -1., 1.])[None, None, None, :, None, None]
    views = p[:, None] + step[:, :, :, None]*vec
    views = F.pixel_shuffle(views.flatten(0, 1).flatten(1, 2), 2).reshape(n, -1, c, h, w)
    # All coefficients below are scored in their own conditional scale.
    dev = (diag-mean).abs()/scale
    scores = dict(deviation=avg(dev), nll=avg(dev+scale.log()), raw_hh=avg(diag.abs()),
                  light=avg(dev[:, :1]))
    if c > 1:
        scores.update(chroma=avg(dev[:, 1:]), raw_chroma=avg(diag[:, 1:].abs()))
    return views.clamp(0., 1.), scores


class Study:
    def __init__(self, src):
        self.src, self.net = src, restore(src)
        old, sha = get(src)
        self.prior = validate(src, TARGET, sha)
        self.det = Detector(src, TARGET, old)
        self.det.restore(base.OUT/src.ds/TARGET)
        c, w = (1, 64) if src.ds == "mstar" else (3, 16)
        g = torch.Generator(device=DEV).manual_seed(A["seed"])
        u = torch.rand((1, A["draws"], c, w, w), device=DEV, generator=g) - 0.5
        self.noise = -u.sign()*torch.log1p(-(2*u.abs()).clamp(max=1-1.e-6))

    def features(self, x, views):
        z = torch.cat((x[:, None], views), dim=1)
        res = [self.det.forward(v) for v in z.flatten(0, 1).split(base.R["max_forward"])]
        f, logits = [torch.cat([r[k] for r in res]).reshape(len(x), z.size(1), -1)
                     for k in ("h", "z")]
        cls = logits.argmax(2)
        vals = self.det.scores(f, cls, "h")
        return vals, cls

    @torch.inference_mode()
    def batch(self, x, verify=False):
        views, local = sample(self.net, x, self.noise)
        if verify:
            torch.testing.assert_close(views[:1], sample(self.net, x[:1], self.noise)[0],
                                       atol=1.e-5, rtol=0)
            for axis in (-1, -2):
                sums = (views-x[:, None]).unfold(axis, 2, 2).sum(-1)
                check(sums.abs().max().item() < 3.e-7, "row or column changed")
            check(views.min() >= 0 and views.max() <= 1, "range")
        feat, cls = self.features(x, views)
        old, old_cls = self.features(x, self.det.sampler(x))
        torch.testing.assert_close(cls[:, 0], old_cls[:, 0])
        scores = dict(joint_md=feat["within_md"], joint_held=feat["held_md"],
                      joint_raw=feat["raw"], **local, within_md=old["within_md"],
                      ordinary_md=old["ordinary_md"])
        out = dict(values=torch.stack(list(scores.values()), 1), views=cls, old=old_cls,
                   rms=avg((views-x[:, None]).square()).sqrt()*A["grid"])
        return list(scores), {k: v.cpu().numpy() for k, v in out.items()}

    def run(self, x, verify=False):
        base.check_x(x, self.src.ds)
        data = []
        for batch in torch.from_numpy(x).split(self.src.batch):
            with paced(self.src.pace):
                names, obs = self.batch(batch.to(DEV), verify and not data)
                data.append(obs)
        rows = {k: np.concatenate([r[k] for r in data]) for k in data[0]}
        check(np.isfinite(rows["values"]).all(), "finite")
        return names, rows


def calibrate(src):
    path = OUT/src.ds
    key = identity(src)
    if (path/"lock.json").exists():
        return locked(src)
    det = Study(src)
    x, meta = src.images("cal17")
    names, obs = det.run(x, True)
    np.savez_compressed(path/"cal.npz", **meta, **obs)
    cut = base.cuts(obs["values"], True)
    with np.load(base.OUT/src.ds/TARGET/"cal.npz") as prev:
        np.testing.assert_array_equal(prev["views"], obs["old"])
        np.testing.assert_array_equal(prev["ids"], meta["ids"])
        np.testing.assert_allclose(obs["values"][:, names.index("within_md")], prev["values"][:, 0],
                                   rtol=1.e-5, atol=1.e-7)
    check(identity(src) == key, "freeze")
    spec = dict(key=key, cal=digest(path/"cal.npz"), pixels=hash_array(x), methods=names,
                cuts=cut.tolist(), primary=P["primary"], n=len(x))
    write(path/"lock.json", spec)
    print(src.ds, len(x), "switches new/old", *[int((obs[k][:, :1] != obs[k]).any(1).sum())
                                             for k in ("views", "old")], "locked", digest(path/"lock.json"))
    return spec


def locked(src):
    path = OUT/src.ds
    config = read(path/"lock.json")
    check(config["key"] == identity(src) and config["cal"] == digest(path/"cal.npz"), "lock")
    with np.load(path/"cal.npz") as obs:
        np.testing.assert_array_equal(base.cuts(obs["values"], True), config["cuts"])
        np.testing.assert_array_equal(obs["ids"], src.ids["cal17"])
    return config


if __name__ == "__main__":
    setup()
    for dataset in P["datasets"]:
        calibrate(Source(dataset))
