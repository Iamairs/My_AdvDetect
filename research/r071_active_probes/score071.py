"""Single-image score functions, fixed before reading the evaluation archive."""
import numpy as np
import torch
from torch.nn import functional as F
import yaml

from base071 import (B, T, OP, E, R, HERE, DEV, EPS, centered, energy, check,
                     net_features, view_features, paced)
from fit071 import learned
from probes071 import (plans, proj_draws, swap_views, reduce_a, interaction_data,
                       response_curve, local_stats, rotated)
from advdetect.detectors.proposed.jad import jpeg_batch

CFG = yaml.safe_load((HERE / "measurement.yaml").read_text(encoding="utf-8"))
check(list(CFG["primary"]) == E["primary"], "score order")


def log_ratio(numerator, denominator):
    return torch.log(numerator + EPS) - torch.log(denominator + EPS)


def original(net, x):
    """Capture the signed final preactivation and exactly the two layers used in JAD."""
    signed, start = [], []
    last = net.backbone.layer4[-1]
    handles = [
        last.relu.register_forward_pre_hook(lambda _, args: signed.append(args[0].mean((-1, -2)))),
        net.backbone.conv1.register_forward_hook(lambda _, __, y: start.append(y.flatten(1))),
    ]
    try:
        raw, stages = net.forward_with_stages(x)
    finally:
        for handle in handles:
            handle.remove()
    check(len(signed) == 2 and len(start) == 1, "ResNet18 hooks")
    pooled = [stage.mean((-2, -1)) for stage in stages]
    return dict(raw=raw, z=centered(raw), mid=torch.cat(pooled[:3], 1), last=pooled[-1],
                signed=signed[-1], first=start[0], maps=stages[-1].flatten(1))


def fixed_weights(x):
    return x.new_full((len(x), 1, 32, 32), 0.5)


def scaled(x):
    a = x.double()
    mu = a.mean(0)
    sd = a.std(0)
    sd[sd < EPS] = 1.0
    return (a - mu) / sd, mu, sd


def distance_fit(x, alpha, labels=None):
    a, mu, sd = scaled(x)
    if labels is None:
        centers = a.mean(0, keepdim=True)
        r = a - centers
    else:
        check(len(torch.unique(labels)) == 10, "missing training category")
        centers = torch.stack([a[labels == i].mean(0) for i in range(10)])
        r = a - centers[labels]
    cov = r.T @ r / (len(x) - len(centers))
    cov.diagonal().add_(alpha)
    return dict(mean=mu, std=sd, centers=centers, inv=torch.linalg.inv(cov))


def distance(x, stat, labels=None):
    h = (x.double() - stat["mean"]) / stat["std"]
    centers = stat["centers"]
    delta = h - (centers if labels is None else centers[labels])
    return ((delta @ stat["inv"]) * delta).sum(1)


@torch.no_grad()
def fit_statistics(net, x, labels, learned_mixer, pace):
    """Normal training measurements only. Separate fixed and learned reference distributions."""
    batches = []
    for a in x.split(R["chunk"]):
        with paced(pace):
            f = original(net, a)
            cols = {k: f[k] for k in ("mid", "last", "signed")}
            for name, w in (("conflict", learned_mixer(a)), ("conflict_fixed", fixed_weights(a))):
                cols[name] = response_curve(net, a, f["z"], w)[0]
            batches.append(cols)
    obs = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    mid, mu, sd = scaled(obs["mid"])
    y = obs["last"].double()
    bias = y.mean(0)
    cov = mid.T @ mid
    cov.diagonal().add_(B["ridge"])
    weight = torch.linalg.solve(cov, mid.T @ (y - bias))
    stats = dict(affine=dict(mean=mu, std=sd, bias=bias, weight=weight),
                 md=distance_fit(obs["signed"], B["md_shrinkage"], labels))
    for key in ("conflict", "conflict_fixed"):
        stats[key] = distance_fit(obs[key], OP["conflict"]["shrinkage"])
    return stats


def permutation_rank(observed, simulated):
    # Leave-one-out distances are proportional to distances from the full mean.
    together = torch.cat((observed[:, None], simulated), 1)
    delta = energy(together - together.mean(1, keepdim=True))
    return (delta[:, :1] > delta[:, 1:]).float().mean(1)


class Detectors:
    def __init__(self, net, seed):
        self.net = net
        self.nets = {name: learned(seed, name) for name in T["steps"]}
        self.g = plans(DEV)
        j = CFG["jpeg_direction"]
        q = 128 // j["block"]
        rng = torch.Generator(device=DEV).manual_seed(j["seed"])
        m = torch.randint(2, (j["repeats"], 1, q, q), device=DEV, generator=rng)
        self.signs = F.interpolate(2 * m.float() - 1, size=128, mode="nearest")
        self.stats = None

    def references(self, x, f):
        z = f["z"]
        gap = z.topk(2, dim=1).values
        a = self.stats["affine"]
        pred = ((f["mid"].double() - a["mean"])/a["std"]) @ a["weight"] + a["bias"]
        jpeg = jpeg_batch(x, B["quality"]).to(x)
        jf = original(self.net, jpeg)
        deep = (f["maps"] - jf["maps"]).norm(dim=1)
        initial = (f["first"] - jf["first"]).norm(dim=1)
        # Additional check of the original JPEG sign idea, not one of the six primaries.
        r = jpeg - x
        bound = torch.minimum(x, 1 - x)
        step = torch.maximum(-bound, torch.minimum(bound, r))
        joint = torch.cat(((x + step)[:, None], x[:, None] + self.signs[None]*step[:, None]), 1)
        h = view_features(self.net, joint.clamp(0, 1), True)[1]
        diff = energy(h - f["maps"][:, None])
        return dict(gap=gap[:, 1]-gap[:, 0], regression=energy(pred - f["last"]),
                    md=distance(f["signed"], self.stats["md"], z.argmax(1)),
                    jpeg=deep, jad=deep/initial.clamp_min(EPS), jpeg_limited=diff[:, 0],
                    jpeg_direction=log_ratio(diff[:, 0], diff[:, 1:].mean(1)))

    def proj(self, x, f):
        result = {}
        for uniform, key in ((False, "proj"), (True, "proj_uniform")):
            variants, loss = proj_draws(x, self.nets["proj"], self.g["proj"], uniform)
            v = view_features(self.net, variants)[1]
            mean = v.mean(1)
            dist = energy(f["last"] - mean)
            spread = v.var(dim=1, correction=1).mean(1)
            result[key] = log_ratio(dist, (1 + 1/v.size(1))*spread)
            result[key + "_raw"] = dist
            result[key + "_spread"] = spread
            result[key + "_rank"] = permutation_rank(f["last"], v)
            if not uniform:
                result["proj_loss"] = loss
                result["proj_rms"] = (variants-x[:, None]).square().flatten(1).mean(1).sqrt()
        return result

    def swap(self, x, f):
        v, h = view_features(self.net, swap_views(x, self.g["swap"]))
        def contrast(t, reference):
            a, b = (t[:, 1:]-reference[:, None]).chunk(2, 1)
            total = t[:, 0]-reference
            return energy(total), energy(a-b).mean(1), energy(a+b-total[:, None]).mean(1)
        d, s, nl = contrast(v, f["z"])
        p, q, _ = contrast(h, f["last"])
        return dict(swap=log_ratio(d, s), swap_all=d, swap_diff=s,
                    swap_interaction=nl, swap_feature=log_ratio(p, q))

    def cancel(self, x, f):
        c = self.nets["cancel"]
        masks = self.g["cancel"][None].expand(len(x), -1, -1, -1, -1).flatten(0, 1)
        n = len(self.g["cancel"])
        base = x.repeat_interleave(n, dim=0)
        a = reduce_a(base, masks)
        z = f["z"].repeat_interleave(n, dim=0)
        change = net_features(self.net, a)[0]-z
        final, shift = c(a, masks, change)
        quiet, _ = c(a, masks, torch.zeros_like(change))
        v = net_features(self.net, final)[0]-z
        u = net_features(self.net, quiet)[0]-z
        agg = lambda h: energy(h).reshape(len(x), n).mean(1)
        first, after, reference = agg(change), agg(v), agg(u)
        return dict(cancel=log_ratio(after, first), cancel_after=after, cancel_a=first,
                    cancel_unconditioned=log_ratio(reference, first), cancel_quiet_raw=reference,
                    cancel_work=agg(shift.flatten(1)))

    def interact(self, x, f):
        u, y, raw, scale = interaction_data(self.net, x, f["z"], self.g["interact"])
        p = self.nets["interact"]
        return dict(interact=p.loss(u, y).mean(1), interact_raw=raw.mean(1),
                    interact_norm=energy(y).mean(1), interact_single=scale.square().mean(1),
                    interact_residual=energy(y-p(u)[0]).mean(1))

    def conflict(self, x, f):
        val = {}
        for key, w in (("conflict", self.nets["conflict"](x)), ("conflict_fixed", fixed_weights(x))):
            curve, a, b = response_curve(self.net, x, f["z"], w)
            val[key] = distance(curve, self.stats[key])
            val[key+"_raw"] = energy(curve)
            val[key+"_detail"] = energy(a)
            val[key+"_coarse"] = energy(b)
        return val

    def invariant(self, x, f):
        rotation = self.nets["invariant"].rotate(local_stats(F.pixel_unshuffle(x, 2)))
        rolled = rotation.roll(tuple(CFG["validation"]["shift_control"]), dims=(-2, -1))
        v = {}
        for name, r in (("invariant", rotation), ("invariant_random", self.g["invariant"]),
                        ("invariant_shuffled", rolled)):
            probes = rotated(x, r)
            z, h = view_features(self.net, probes, maps=True)
            v[name] = energy(h-f["maps"][:, None]).mean(1)
            v[name + "_z"] = energy(z-f["z"][:, None]).mean(1)
            if name == "invariant":
                v["invariant_rms"] = (probes-x[:, None]).square().flatten(1).mean(1).sqrt()
        v["invariant_relative"] = log_ratio(v["invariant"], v["invariant_random"])
        return v

    @torch.no_grad()
    def measure(self, x, include_references=True, pace=None):
        check(not self.net.training and all(not p.training for p in self.nets.values()), "evaluation mode")
        f = original(self.net, x)
        scores = self.references(x, f) if include_references else {}
        for name in E["primary"]:
            if pace is not None:
                torch.cuda.synchronize()
                pace()
            scores.update(getattr(self, name)(x, f))
        return f["raw"], scores


@torch.no_grad()
def process(detectors, x, pace):
    blocks = []
    for i in range(0, len(x), R["chunk"]):
        with paced(pace):
            sl = x[i:i+R["chunk"]]
            if isinstance(sl, np.ndarray):
                sl = torch.from_numpy(np.array(sl)).to(DEV)
            k = len(sl)
            if k < R["chunk"]:
                sl = torch.cat([sl, sl[-1:].expand(R["chunk"]-k, -1, -1, -1)])
            z, s = detectors.measure(sl, pace=pace)
            z = z[:k]
            a = torch.stack([v[:k].double() for v in s.values()], 1).cpu().numpy()
            check(a.shape == (k, len(s)), "row count")
            check(np.isfinite(a).all(), "non-finite scores")
            blocks.append((z.cpu().numpy(), a))
    z = np.concatenate([p[0] for p in blocks])
    matrix = np.concatenate([p[1] for p in blocks])
    scores = {k: matrix[:, j] for j, k in enumerate(s)}
    return dict(z=z, pred=z.argmax(1), **scores)
