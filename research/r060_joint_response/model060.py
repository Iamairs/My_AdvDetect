"""Conditional joint responses from one masked Layer2 map and two disjoint queries."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
OLD = ROOT / P["reader"]
for filename, expected in P["bind"].items():
    if hashlib.sha256((OLD / filename).read_bytes()).hexdigest() != expected:
        raise ValueError(filename)
sys.path.insert(0, str(OLD))
from core059 import (
    OUT as PRIOR, DEV, INFO, check, checked_model, digest, hash_array, paced, read, source,
    validate, write, setup as prior_setup,
)

D, M, N, T, V, E = (P[k] for k in ("data", "mask", "model", "training", "development", "evaluation"))
K = len(INFO["classes"])
check((INFO["weight"], INFO["data"], INFO["digest"]) ==
      (D["weight"], D["name"], D["manifest"]), "frozen model or data")
check(K == 10 and D["model"] == "resnet18" and D["fold"] == 0, "pilot only")
check(M["side"] == 8 and M["detail"] == 2 and N["stage"] == 2, "resolution")
check(N["rank"] == 3 and N["width"] % N["heads"] == 0, "head dimensions")


def signature(*names):
    return {f: digest(HERE / f) for f in ("protocol.yaml", "model060.py", *names)}


def setup():
    prior_setup()
    torch.manual_seed(T["seed"])
    np.random.seed(T["seed"])


def locked(name):
    path = PRIOR / name
    check(digest(path) == P["previous"][name], name)
    return path


def fixed(batch=1, device="cpu"):
    a = torch.zeros((2, M["side"], M["side"]), dtype=torch.bool, device=device)
    for i, key in enumerate(("a", "b")):
        for y, x in M[key]:
            a[i, y, x] = True
    return a.unsqueeze(0).expand(batch, -1, -1, -1)


def random_masks(n, gen):
    """Greedy independent sets in a four-neighbor grid. Randomize A/B after placement."""
    side, m = M["side"], M["group"]
    out = np.zeros((n, 2, side * side), bool)
    for row in out:
        while True:
            occupied = np.zeros((side + 2, side + 2), bool)
            chosen = []
            for p in gen.permutation(side * side):
                y, x = divmod(int(p), side)
                if occupied[y + 1, x + 1]:
                    continue
                chosen.append(p)
                occupied[y:y+3, x+1] = True
                occupied[y+1, x:x+3] = True
                if len(chosen) == 2 * m:
                    break
            if len(chosen) == 2 * m:
                break
        ids = gen.permutation(chosen)
        row[0, ids[:m]], row[1, ids[m:]] = True, True
    return torch.from_numpy(out.reshape(n, 2, side, side))


def shuffled(masks):
    """Exchange half the sites across the two groups. Keep C and measured responses fixed."""
    base = fixed()[0].flatten(1).numpy()
    rng = np.random.default_rng(M["shuffle_seed"])
    new = base.copy()
    for row in base:
        sel = rng.permutation(np.flatnonzero(row))[:M["group"] // 2]
        new[:, sel] = ~base[:, sel]
    alt = torch.as_tensor(new, device=masks.device).reshape(1, 2, M["side"], M["side"])
    check(torch.equal(masks, fixed(len(masks), masks.device)), "shuffle only the fixed pattern")
    return alt.expand_as(masks)


def up(mask, size):
    k = size // M["side"]
    return mask.repeat_interleave(k, dim=-2).repeat_interleave(k, dim=-1)


def views(x, mask):
    """Everything starts from x. Only the masked chip C can reach the predictor."""
    size = x.shape[-1]
    low = F.avg_pool2d(x, M["detail"], M["detail"])
    low = F.interpolate(low, size=(size, size), mode="nearest")
    a, b = up(mask, size).chunk(2, dim=1)
    return torch.where(a | b, low, x), torch.where(b, low, x), torch.where(a, low, x)


@torch.no_grad()
def observe(net, x, mask):
    c, xa, xb = views(x, mask)
    z0, maps = net.forward_with_stages(c)
    stage = maps[N["stage"] - 1]
    za, zb = net(xa), net(xb)
    return stage, z0, torch.stack([za - z0, zb - z0], dim=1)


def positions():
    coord = torch.linspace(-1, 1, 16)
    y, x = torch.meshgrid(coord, coord, indexing="ij")
    return torch.stack([x, y, x.square(), y.square(), x*y], dim=-1).reshape(1, -1, 5)


def aggregate(tokens, mask):
    membership = up(mask, 16).flatten(2).to(tokens.dtype)
    return (membership @ tokens) / membership.sum(-1, keepdim=True)


def descriptors(h, mask):
    """Visible region, other region, global mean. Shared linear readout across A/B."""
    t = h.flatten(2).transpose(1, 2)
    grid = positions().to(h).expand(len(h), -1, -1)
    sub = aggregate(torch.cat([t, grid], dim=-1), mask)
    all_features = t.mean(1, keepdim=True).expand(-1, 2, -1)
    return torch.cat([sub, sub.flip(1), all_features], dim=-1)


class ResponseHead(nn.Module):
    def __init__(self, class_weights):
        super().__init__()
        w = N["width"]
        self.register_buffer("classes", F.normalize(class_weights.detach().float(), dim=-1))
        self.register_buffer("xy", positions())
        self.image = nn.Conv2d(128, w, 1)
        self.place = nn.Linear(self.xy.size(-1) + 1, w)
        self.label = nn.Linear(self.classes.size(-1), w, bias=False)
        self.key_norm = nn.LayerNorm(w)
        self.query_norm = nn.LayerNorm(w)
        self.attn = nn.MultiheadAttention(w, N["heads"], batch_first=True, dropout=0.0)
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, N["mlp"]), nn.SiLU(),
                                 nn.Linear(N["mlp"], 2 + N["rank"]))
        with torch.no_grad():
            self.out[-1].weight[2:] *= N["factor_init"]
            self.out[-1].bias[2:] *= N["factor_init"]

    def forward(self, h, mask):
        qmap = self.image(h).flatten(2).transpose(1, 2)
        union = up(mask.any(dim=1, keepdim=True), 16).flatten(2).transpose(1, 2)
        position = self.place(torch.cat([self.xy.expand(len(h), -1, -1), union.to(h.dtype)], dim=-1))
        memory = self.key_norm(qmap + position)
        shared_queries = aggregate(memory, mask)
        category = self.label(self.classes) * self.classes.size(1)**0.5
        query = shared_queries[:, :, None, :] + category[None, None, :, :]
        query = self.query_norm(query.flatten(1, 2))
        readout, _ = self.attn(query, memory, memory, need_weights=False)
        param = self.out(readout + query)
        mu = param[:, :, 0].reshape(-1, 2, K)
        mu = mu - mu.mean(dim=-1, keepdim=True)
        std = F.softplus(param[:, :, 1]) + N["min_scale"]
        coeff = param[:, :, 2:]
        covariance = torch.diag_embed(std.square()) + coeff @ coeff.transpose(-2, -1)
        return mu, covariance


def contrast_basis():
    """Two independent Helmert bases, projecting out one common shift per response."""
    basis = torch.zeros(K - 1, K, dtype=torch.float64)
    for i in range(1, K):
        basis[i-1, :i] = 1
        basis[i-1, i] = -i
    basis = F.normalize(basis, dim=1)
    return torch.block_diag(basis, basis)


def joint_loss(truth, mean, cov, basis):
    error = (truth - mean).flatten(1) @ basis.T
    lower = torch.linalg.cholesky(basis @ cov @ basis.T)
    white = torch.linalg.solve_triangular(lower, error.unsqueeze(-1), upper=False)
    nll = white.square().sum((1, 2)) / 2 + lower.diagonal(dim1=1, dim2=2).log().sum(1)
    return nll.mean() / basis.shape[0] + 0.5 * np.log(2 * np.pi)
