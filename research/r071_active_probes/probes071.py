"""Six interventions on a single amplitude image. No access to a clean counterpart."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from base071 import OP, T, EPS, centered, energy, view_features


class Local(nn.Module):
    """A shared design for small, separately trained spatial networks."""
    def __init__(self, cin, cout):
        super().__init__()
        c = T["channels"]
        self.front = nn.Conv2d(cin, c, 3, padding=1)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, c, 1))
            for _ in range(2)
        ])
        self.end = nn.Sequential(nn.SiLU(), nn.Conv2d(c, cout, 1))

    def forward(self, v):
        h = self.front(v)
        for layer in self.layers:
            h = h + layer(h)
        return self.end(h)


def local_stats(p):
    m = p.mean(1, keepdim=True)
    mu = F.avg_pool2d(m, 3, 1, padding=1, count_include_pad=False)
    rms = F.avg_pool2d(p.square().mean(1, True), 3, 1, padding=1, count_include_pad=False)
    sd = (rms - mu.square()).clamp_min(0).sqrt() + 1 / 255
    return torch.cat(((p - mu) / sd, mu * 4, sd * 10), 1)


# 1. In each chosen 2x2 cell there is exactly one free coordinate.
def mask_proj(device, parity=0):
    i = torch.arange(64, device=device)
    return ((i[:, None] + i) % 2 == parity)[None, None]


def polytope(x, mask):
    p = F.pixel_unshuffle(x, 2)
    a, b, c, d = p.chunk(4, 1)
    # Admissible change in (+,-,-,+) direction. Keep the two row and column sums.
    below = torch.minimum(torch.minimum(a, d), 1 - torch.maximum(b, c))
    above = torch.minimum(torch.minimum(b, c), 1 - torch.maximum(a, d))
    sign = p.new_tensor([1, -1, -1, 1])[None, :, None, None]
    span = (above + below).clamp_min(0)
    # Midpoints prevent the net from observing which of the admissible values was present.
    mid = torch.where(mask, p + 0.5 * (above - below) * sign, p)
    context = torch.cat([local_stats(mid), span * mask * 5, mask.expand_as(span).float()], 1)
    target = (below / span.clamp_min(EPS)).clamp(0, 1)
    return context, mid, span, target, sign


def conditional_loss(pred, t, active):
    """Interpolate labels on a [0,1] grid. The measurement is not a density in pixel units."""
    h = t * (pred.shape[1] - 1)
    j = h.long()
    k = (j + 1).clamp_max(pred.shape[1] - 1)
    ll = pred.log_softmax(1)
    loss = -torch.lerp(ll.gather(1, j), ll.gather(1, k), h - j)
    return (loss * active).flatten(1).sum(1) / active.flatten(1).sum(1).clamp_min(1)


def proj_draws(x, conditional, draws, uniform=False):
    mask = mask_proj(x.device)
    v, mid, width, t, sign = polytope(x, mask)
    logits = conditional(v)
    bins = logits.size(1)
    loss = conditional_loss(logits, t, mask & (width > EPS))
    cdf = logits.softmax(1).cumsum(1).permute(0, 2, 3, 1).contiguous()
    if uniform:
        sample = draws.expand(x.size(0), -1, -1, -1)
    else:
        u = draws.expand(x.size(0), -1, -1, -1).contiguous()
        sample = torch.searchsorted(cdf, u).clamp_max(bins - 1).float() / (bins - 1)
    sample = sample.permute(0, 3, 1, 2)
    # Use the same grid rule for continuous and stored inputs. Exact 8-bit cells remain 8-bit.
    q = (width * OP["proj"]["bins_per_unit"]).round().clamp_min(1)
    sample = (sample * q).round() / q
    step = (sample - 0.5) * width * mask
    views = (mid[:, None] + step[:, :, None] * sign[:, None]).clamp(0, 1)
    return F.pixel_shuffle(views.flatten(0, 1), 2).unflatten(0, sample.shape[:2]), loss


# 2. A common, precomputed panel of disjoint horizontal/vertical swaps.
def swap_plan(device):
    cfg = OP["swap"]
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["pairs"]
    i = rng.choice(64 ** 2, size=n, replace=False)
    axis = rng.integers(2, size=n)
    side = rng.integers(2, size=n)
    a = (i // 64) * 256 + (i % 64) * 2 + np.where(axis, 128, 1) * side
    b = a + np.where(axis, 1, 128)
    coin = rng.integers(2, size=(cfg["partitions"], n)).astype(bool)
    masks = np.concatenate((np.ones((1, n), bool), coin, ~coin))
    perm = np.tile(np.arange(128**2), (len(masks), 1))
    for row, mask in zip(perm, masks):
        row[a[mask]] = b[mask]
        row[b[mask]] = a[mask]
    return torch.as_tensor(perm, dtype=torch.long, device=device)


def swap_views(x, perm):
    return x.flatten(1)[:, perm].reshape(len(x), len(perm), 1, 128, 128)


# 3. Reduce local contrast in A. Learn bounded contrast changes confined to B.
def cancel_plan(device):
    cfg = OP["cancel"]
    n = 128 // cfg["tile"]
    rng = np.random.default_rng(cfg["seed"])
    masks = [rng.permutation(n*n) < n*n//2 for _ in range(cfg["partitions"])]
    a = torch.as_tensor(np.stack(masks).reshape(-1, 1, n, n), device=device)
    return F.interpolate(a.float(), size=64, mode="nearest")


def reduce_a(x, mask):
    p = F.pixel_unshuffle(x, 2)
    detail = p - p.mean(1, True)
    return F.pixel_shuffle(p - OP["cancel"]["factor"] * detail * mask, 2)


class Compensator(nn.Module):
    def __init__(self):
        super().__init__()
        self.feedback = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 8))
        self.predict = Local(15, 1)

    def forward(self, a, mask, response):
        p = F.pixel_unshuffle(a, 2)
        delta = self.feedback(response)[:, :, None, None].expand(-1, -1, 64, 64)
        raw = self.predict(torch.cat((local_stats(p), mask, delta), 1))
        gain = raw.tanh() * OP["cancel"]["bound"] * (1 - mask)
        h = p - p.mean(1, True)
        # Bound a positive gain per cell so that no component clips. Negative gains are convex.
        room = torch.where(h >= 0, 1 - p, p)
        upper = (room / h.abs().clamp_min(EPS)).amin(dim=1, keepdim=True)
        shift = torch.minimum(gain, upper) * h
        return F.pixel_shuffle((p + shift).clamp(0, 1), 2), shift


# 4. Nonlinear mixed differences between pairs of distant tiles.
def interaction_plan(device):
    cfg = OP["interact"]
    q = cfg["grid"]
    cell = torch.eye(q*q, device=device).reshape(q*q, 1, q, q)
    cell = F.interpolate(cell, size=128, mode="nearest")
    pairs = [(i, j) for i in range(q*q) for j in range(i+1, q*q)
             if max(abs(i//q - j//q), abs(i%q - j%q)) >= q//2]
    idx = np.random.default_rng(cfg["seed"]).choice(len(pairs), cfg["pairs"], replace=False)
    ind = torch.as_tensor([pairs[i] for i in idx], device=device)
    a, b = cell[ind[:, 0]], cell[ind[:, 1]]
    positions = torch.stack((ind // q, ind % q), -1).float().flatten(1) / (q - 1)
    return torch.cat((a, b, a + b), dim=0), positions


def interaction_data(net, x, z, plan):
    cfg = OP["interact"]
    masks, where = plan
    coarse = F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode="nearest")
    step = cfg["factor"] * (coarse - x)
    states = x[:, None] + step[:, None] * masks[None]
    v, _ = view_features(net, states)
    a, b, ab = (v - z[:, None]).chunk(3, 1)
    y = ab - a - b
    scale = (energy(a) + energy(b)).sqrt() + cfg["floor"]
    size = (step.square().flatten(1) @ masks.flatten(1).T / masks[0].sum()).sqrt()
    amp = torch.stack(size.chunk(3, 1)[:2], -1)
    u = torch.cat((a / scale[..., None], b / scale[..., None], scale.log()[..., None],
                   amp * 100, where[None].expand(len(x), -1, -1)), -1)
    return u, y / scale[..., None], energy(y), scale


class Interactions(nn.Module):
    """Predict a mixed response and its scale from the two separate measurements."""
    def __init__(self):
        super().__init__()
        w = 2 * T["channels"]
        self.net = nn.Sequential(nn.Linear(27, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 11))

    def forward(self, x):
        a = self.net(x)
        return centered(a[..., :10]), a[..., 10].clamp(-10, 4)

    def loss(self, x, y):
        mean, log_var = self(x)
        return energy(y - mean) * (-log_var).exp() + log_var


# 5. Choose how much of the intermediate scale belongs to the structure.
class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = Local(6, 1)

    def forward(self, x):
        m2 = F.avg_pool2d(x, 2)
        u = self.mix(local_stats(F.pixel_unshuffle(m2, 2))).tanh()
        # Fixed mean mixing weight. The network cannot set every weight to one.
        return 0.5 + OP["conflict"]["radius"] * (u - u.mean((-2, -1), keepdim=True))


def split_bands(x, w):
    m2 = F.avg_pool2d(x, 2)
    m4 = F.interpolate(F.avg_pool2d(m2, 2), scale_factor=2, mode="nearest")
    low = m4 + w.repeat_interleave(2, -2).repeat_interleave(2, -1) * (m2 - m4)
    coarse = F.interpolate(low, scale_factor=2, mode="nearest")
    toward = x.mean((-2, -1), keepdim=True) - low
    local = F.pixel_unshuffle(x, 2)
    shift = torch.maximum(-local.amin(1, True), torch.minimum(toward, 1 - local.amax(1, True)))
    return coarse, F.interpolate(shift, scale_factor=2, mode="nearest")


def response_curve(net, x, z, weights):
    coarse, shift = split_bands(x, weights)
    t = x.new_tensor(OP["conflict"]["steps"])[None, :, None, None, None]
    down = torch.lerp(x[:, None], coarse[:, None], t)
    up = x[:, None] + shift[:, None] * t
    v, _ = view_features(net, torch.cat((down, up), 1).clamp(0, 1))
    a, b = (v - z[:, None]).chunk(2, 1)
    return (a - b).flatten(1), a.flatten(1), b.flatten(1)


# 6. Three equal-energy, orthogonal directions per 2x2 patch.
def rotation(raw):
    # Explicit unit-quaternion formula, one orthogonal matrix at every spatial location.
    q = raw.movedim(1, -1)
    norm = q.norm(dim=-1, keepdim=True)
    identity = q.new_tensor([1., 0., 0., 0.])
    a, b, c, d = torch.where(norm > EPS, q / norm.clamp_min(EPS), identity).unbind(-1)
    cells = [1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c),
             2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b),
             2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]
    return torch.stack(cells, -1).reshape(*a.shape, 3, 3)


def rotated(x, rotation_map):
    cfg = OP["invariant"]
    p = F.pixel_unshuffle(x, 2)
    width = ((p - p.mean(1, True)).square().mean(1, True)).sqrt()
    cap = torch.minimum(p, 1 - p).amin(1, True)
    scale = torch.minimum(cap, cfg["scale"] * width + cfg["floor"])
    basis = x.new_tensor([[1., 1., 1.], [-1., 1., -1.], [1., -1., -1.], [-1., -1., 1.]]) * 0.5
    # Directions are the spatial rows of the rotation in the 3D zero-mean basis.
    direction = (rotation(rotation_map) @ basis.T).permute(0, 3, 4, 1, 2)
    moved = p[:, None] + direction * scale[:, None]
    return F.pixel_shuffle(moved.flatten(0, 1), 2).reshape(len(x), 3, 1, 128, 128).clamp(0, 1)


class Invariant(nn.Module):
    def __init__(self):
        super().__init__()
        self.rotate = Local(6, 4)

    def forward(self, x):
        p = F.pixel_unshuffle(x, 2)
        return rotated(x, self.rotate(local_stats(p)))


def predictor(key):
    return dict(proj=lambda: Local(8, OP["proj"]["levels"]), interact=Interactions,
                cancel=Compensator, conflict=Mixer, invariant=Invariant)[key]()


def plans(device):
    def generator(name):
        return torch.Generator(device=device).manual_seed(OP[name]["seed"])
    return {
        "proj": torch.rand((1, 64, 64, OP["proj"]["draws"]), device=device, generator=generator("proj")),
        "swap": swap_plan(device),
        "cancel": cancel_plan(device),
        "interact": interaction_plan(device),
        "invariant": torch.randn((1, 4, 64, 64), device=device, generator=generator("invariant")),
    }
