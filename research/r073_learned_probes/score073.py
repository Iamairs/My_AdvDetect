"""仅接收待测图。检测和配对解释由不同入口完成。"""

import numpy as np
import torch
from torch.nn import functional as F

from ops073 import (
    OUT,
    T,
    C,
    E,
    base as b,
    trunk,
    tail,
    models,
    hidden,
    mirror,
    turn_pair,
    random_axis,
    random_basis,
)
from fit073 import ORIG, fitted, path
from fit071 import learned
from probes071 import local_stats, plans, rotated
from score071 import CFG

FAMILIES = {
    "turn": ["turn", "turn_random", "turn_roll", "shrink"],
    "mirror": ["mirror", "mirror_fixed", "pixel"],
    "hidden": ["hidden", "hidden_fixed", "local", "hidden_random"],
    "old": ["old", "old_random", "old_roll"],
}
KEYS = sum(FAMILIES.values(), [])
VARIANTS = ("", "_cov", "_map", "_move")
NAMES = [k + v for k in KEYS for v in VARIANTS]
b.check(len(set(NAMES)) == len(NAMES) and set(E["main"]) <= set(KEYS), "unique score names")


def fit_moments(views):
    # Each image contributes the same number of vectors within a given operation.
    x = views.flatten(0, 1).double().cpu()
    mu = x.mean(0)
    x = x - mu
    cov = x.T @ x / (len(x) - 1)
    ridge = cov.diagonal().mean() * C["ridge"]
    b.check(ridge > 0, "degenerate scatter")
    cov.diagonal().add_(ridge)
    # Squared norm after whitening, with the same regularization for all comparisons.
    L = torch.linalg.cholesky(cov)
    return dict(
        mu=mu,
        whitening=torch.linalg.solve_triangular(
            L, torch.eye(len(mu), dtype=L.dtype), upper=False
        ).T.contiguous(),
        ridge=ridge,
    )


def calibrated(delta, stats):
    v = (delta.double() - stats["mu"]) @ stats["whitening"]
    return v.square().sum(-1).mean(1)


def to_device(data):
    return {k: {f: v.to(b.DEV) for f, v in r.items()} for k, r in data.items()}


def chunks(x):
    for i in range(0, len(x), T["batch"]):
        a = x[i : i + T["batch"]]
        if isinstance(a, np.ndarray):
            a = torch.from_numpy(np.ascontiguousarray(a))
        a = a.to(b.DEV)
        n = len(a)
        if n < T["batch"]:
            a = torch.cat([a, a[-1:].expand(T["batch"] - n, -1, -1, -1)])
        yield a, n


class Reader:
    def __init__(self, seed, net):
        self.lock = fitted(seed)
        self.net = net
        self.probes = models()
        for name, p in self.probes.items():
            p.load_state_dict(torch.load(path(seed, name), map_location="cpu", weights_only=True))
            p.to(b.DEV).eval().requires_grad_(False)
        self.old = learned(ORIG, "invariant")
        self.r = plans(b.DEV)["invariant"]
        self.axis = random_axis(b.DEV)
        self.basis = torch.load(OUT / "basis.pt", map_location=b.DEV, weights_only=True)
        self.random = random_basis(self.basis)
        self.stats = None
        b.check(not net.training and not any(p.training for p in self.probes.values()), "evaluation mode")

    def variants(self, x, h, keys):
        p = self.probes
        if set(keys) & set(FAMILIES["turn"]):
            raw = p["turn"].raw(x)
            if "turn" in keys:
                yield "turn", turn_pair(x, raw)
            if "turn_random" in keys:
                yield "turn_random", turn_pair(x, self.axis)
            if "turn_roll" in keys:
                yield "turn_roll", turn_pair(x, raw.roll(tuple(C["shift_control"]), (-2, -1)))
            if "shrink" in keys:
                mean = F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode="nearest")
                yield "shrink", torch.lerp(x, mean, C["turn"]["attenuation"])[:, None]
        for k in FAMILIES["mirror"]:
            if k in keys:
                yield k, mirror(x, p.get(k), parity=0)[:, None]
        for k in FAMILIES["hidden"]:
            if k in keys:
                yield k, hidden(h, self.random if k == "hidden_random" else self.basis, p.get(k))[:, None]
        if set(keys) & set(FAMILIES["old"]):
            rot = self.old.rotate(local_stats(F.pixel_unshuffle(x, 2)))
            shift = tuple(CFG["validation"]["shift_control"])
            for k, r in (("old", rot), ("old_random", self.r), ("old_roll", rot.roll(shift, (-2, -1)))):
                if k in keys:
                    yield k, rotated(x, r)

    def responses(self, x, keys, save_details=True):
        h = trunk(self.net, x)
        signed, maps, z = tail(self.net, h)
        base = dict(z=z, pred=z.argmax(-1), signed=signed)
        deltas, aux = {}, {}
        for k, y in self.variants(x, h, keys):
            internal = k in FAMILIES["hidden"]
            v = y.flatten(0, 1)
            b.check(len(v) <= C["batch_views"], "number of views")
            a, f, q = tail(self.net, v if internal else trunk(self.net, v))
            delta = a.unflatten(0, (len(x), -1)) - signed[:, None]
            deltas[k] = delta
            if save_details:
                aux[k + "_map"] = (
                    (f.unflatten(0, (len(x), -1)) - maps[:, None]).square().flatten(2).mean(2).mean(1)
                )
                aux[k + "_move"] = (y - (h if internal else x)[:, None]).square().flatten(1).mean(1)
                aux[k + "_after"] = q.argmax(1).view(len(x), -1)
                aux[k + "_delta"] = delta.mean(1)
        b.check(set(deltas) == set(keys), "missing probe")
        return base, deltas, aux

    @torch.inference_mode()
    def fit(self, x, pace):
        rows = []
        for a, n in chunks(x):
            with b.paced(pace):
                _, delta, _ = self.responses(a, KEYS, False)
                rows.append({k: v[:n].cpu() for k, v in delta.items()})
        stats = {k: fit_moments(torch.cat([row[k] for row in rows])) for k in KEYS}
        self.stats = to_device(stats)
        return stats

    def scores(self, x, keys=KEYS):
        obs, delta, extra = self.responses(x, keys)
        for k, u in delta.items():
            obs[k] = u.square().mean((1, 2))
            obs[k + "_cov"] = calibrated(u, self.stats[k])
        obs.update(extra)
        return obs

    @torch.inference_mode()
    def process(self, x, pace, keys=KEYS):
        blocks = []
        for a, n in chunks(x):
            with b.paced(pace):
                result = self.scores(a, keys)
                blocks.append({k: v[:n].cpu().numpy() for k, v in result.items()})
        ans = {k: np.concatenate([row[k] for row in blocks]) for k in blocks[0]}
        b.check(all(np.isfinite(v).all() and len(v) == len(x) for v in ans.values()), "nonfinite score")
        return ans
