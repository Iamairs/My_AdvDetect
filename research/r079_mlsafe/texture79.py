"""ML-SAFE features on unnormalised signed maps with fixed training-only bins."""
import torch
from common79 import P
from maps79 import map_batches

T = P["texture"]
NAMES = ("contrast", "dissimilarity", "sum_p_log_p", "asm", "homogeneity",
         "correlation", "mean", "std", "skewness", "kurtosis")


def fit_bounds(models, images):
    rng = torch.Generator().manual_seed(T["seed"])
    sampled = {}
    for _, maps, _ in map_batches(models, images, raw_convs=True):
        for name, x in maps.items():
            flat = x.flatten(2)
            indices = torch.randint(flat.shape[2], (len(x), 1, T["calibration_pixels"]), generator=rng)
            part = flat.gather(2, indices.to(x.device).expand(-1, x.shape[1], -1))
            sampled.setdefault(name, []).append(part.cpu())
    bounds = {}
    for name, values in sampled.items():
        pixels = torch.cat(values).transpose(0, 1).flatten(1)
        limits = torch.quantile(pixels.abs(), T["quantile"], dim=1)
        assert torch.all(limits > 0) and torch.isfinite(limits).all()
        bounds[name] = limits.cuda()
    return bounds


def cooccurrence(q, levels):
    # Pool distance-one pairs from all four orientations, symmetrise, then normalise.
    n, h, w = q.shape
    hist = torch.zeros(n, levels * levels, device=q.device)
    for dy, dx in T["directions"]:
        left = q[:, :h-dy, max(0, -dx):w-max(0, dx)]
        right = q[:, dy:, max(0, dx):w-max(0, -dx)]
        pairs = (left * levels + right).flatten(1)
        hist.scatter_add_(1, pairs, torch.ones_like(pairs, dtype=hist.dtype))
    hist = hist.reshape(n, levels, levels).double()
    hist = hist + hist.transpose(1, 2)
    return hist / hist.sum((1, 2), keepdim=True)


def features(x, bounds):
    b, layers, h, w = x.shape
    levels = T["levels"]
    scaled = (x / bounds[None, :, None, None]).clamp(-1, 1)
    bins = ((scaled + 1) * (levels - 1) / 2).round().long()
    p = cooccurrence(bins.view(-1, h, w), levels)
    idx = torch.arange(levels, device=x.device, dtype=p.dtype)
    diff = idx[:, None] - idx[None, :]
    contrast = (p * diff.square()).sum((1, 2))
    dissimilarity = (p * diff.abs()).sum((1, 2))
    entropy = torch.special.xlogy(p, p).sum((1, 2))
    asm = p.square().sum((1, 2))
    homogeneity = (p / (1 + diff.square())).sum((1, 2))
    marginal = p.sum(dim=2)
    delta = idx - (marginal * idx).sum(1, keepdim=True)
    var = (marginal * delta.square()).sum(1)
    cov = (p * delta[:, :, None] * delta[:, None, :]).sum((1, 2))
    corr = torch.where(var > 1e-12, cov / var.clamp_min(1e-12), torch.ones_like(var))
    raw = x.flatten(0, 1).flatten(1)
    mean = raw.mean(1)
    std = raw.std(1, correction=0)
    z = (raw - mean[:, None]) / std.clamp_min(1e-20)[:, None]
    skew = z.pow(3).mean(1)
    kurtosis = z.pow(4).mean(1)
    stats = torch.stack([contrast, dissimilarity, entropy, asm, homogeneity, corr,
                         mean, std, skew, kurtosis], dim=1)
    return stats.reshape(b, layers, len(NAMES)).float()


def describe(models, images, bounds):
    batches, labels = [], []
    for pred, maps, _ in map_batches(models, images, raw_convs=True):
        labels.append(pred.cpu())
        batches.append({k: features(x, bounds[k]).cpu() for k, x in maps.items()})
    data = {k: torch.cat([v[k] for v in batches]) for k in bounds}
    assert all(torch.isfinite(x).all() for x in data.values())
    return torch.cat(labels).numpy(), data
