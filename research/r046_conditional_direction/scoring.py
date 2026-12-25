"""Single-image scoring. No labels, matched clean chips, file metadata or galleries."""

import torch
from directions import direction, dot, gap, random_phase, same_pair, unit
from study import P

S = P["score"]


def directional_variance(estimate, y, u, retain_graph=False):
    # One reverse pass gives J.T @ u. Its dot product with u equals u.T @ J @ u.
    with torch.enable_grad():
        du, = torch.autograd.grad(estimate, y, grad_outputs=u.detach(), retain_graph=retain_graph)
    return dot(du, u.detach())


def normalize_projection(residual, u, length, slope, sigma):
    numerator = dot(residual, u).square()
    # Deterministic fallback if a direction vanishes: zero projected evidence.
    bad_grad = length <= S["grad_floor"]
    numerator = numerator.masked_fill(bad_grad, 0)
    variance = slope.clamp_min(S["slope_floor"]) * sigma ** 2
    return numerator, numerator / variance


@torch.no_grad()
def one_draw(net, denoiser, x, noise, z, rng=None, other=None, controls=True):
    """Noise is a standard normal draw. Keep the actual observation unbounded."""
    sigma = denoiser.sigma
    y = (x + sigma * noise).requires_grad_(True)
    # Float32 denoiser derivatives. The classifier retains its original evaluation settings.
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        estimate = denoiser(y)
    d = estimate.detach()
    residual = x - d
    u, length, pair, zd = direction(net, d, S["grad_floor"])
    dirs = {"": (u, length)}
    if controls:
        dirs["phase_"] = unit(random_phase(u, rng), S["grad_floor"])
        if other is not None:
            dirs["other_"] = direction(other, d, S["grad_floor"])[:2]
    result = {}
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for j, (prefix, (v, size)) in enumerate(dirs.items()):
            slope = directional_variance(estimate, y, v, j + 1 < len(dirs))
            proj, score = normalize_projection(residual, v, size, slope, sigma)
            result.update({prefix + "proj": proj, prefix + "standard": score,
                           prefix + "slope": slope, prefix + "grad": size})
    if not controls:
        return result["standard"]
    # The noise-only control must still send a valid [0,1] chip into the classifier.
    zn = net(y.detach().clamp(0, 1))
    noisy_pair = zn.topk(2, 1).indices
    pair_x = z.topk(2, dim=1).indices
    result.update(
        pixel=residual.square().mean((1, 2, 3)),
        gap_change=(gap(z, pair) - gap(zd, pair)).abs(),
        noise_gap=(gap(z, noisy_pair) - gap(zn, noisy_pair)).abs(),
        same_pair=same_pair(pair, pair_x),
        disjoint=(pair[:, :, None] != pair_x[:, None, :]).all(2).all(1),
        same_top=pair[:, 0].eq(pair_x[:, 0]),
        signed=dot(residual, u), den_pred=pair[:, 0], den_runner_up=pair[:, 1],
        injected=dot(sigma * noise, u), correction=dot(y.detach() - d, u),
    )
    return result


@torch.no_grad()
def batch_scores(net, denoiser, x, draws, rng, other=None):
    z = net(x)
    top = z.topk(2, 1)
    # Larger scores always mean more anomalous. Negative margins are intentional.
    result = dict(pred=top.indices[:, 0], runner_up=top.indices[:, 1], logits=z,
                  low_margin=top.values[:, 1] - top.values[:, 0],
                  low_confidence=1 - z.double().softmax(1).amax(1))
    parts = [one_draw(net, denoiser, x, e, z, rng, other) for e in draws]
    result.update({k: torch.stack([p[k] for p in parts], dim=1) for k in parts[0]})
    return result
