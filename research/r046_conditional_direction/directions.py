"""Direction and negative controls for frozen models. Scores only, no input updates."""

import torch


def dot(a, b):
    return (a * b).flatten(1).sum(1)


def unit(a, eps=1e-12):
    size = a.flatten(1).norm(dim=1)
    return (a.flatten(1) / size.clamp_min(eps)[:, None]).reshape_as(a), size


def gap(z, pair):
    top = z.gather(1, pair)
    return top[:, 0] - top[:, 1]


def direction(net, image, eps=1e-12):
    # Hold the estimate fixed while differentiating the chosen logit gap.
    with torch.enable_grad():
        point = image.detach().requires_grad_(True)
        z = net(point)
        pair = z.detach().topk(2, dim=1).indices
        g, = torch.autograd.grad(gap(z, pair).sum(), point)
    u, length = unit(g, eps)
    return u, length, pair, z.detach()


def same_pair(first, second):
    return first.sort(1).values.eq(second.sort(1).values).all(1)


def random_phase(field, rng):
    # A real Gaussian field gives Hermitian-symmetric phases including the DC/Nyquist bins.
    noise = torch.randn(field.shape, generator=rng, device=field.device, dtype=field.dtype)
    phase = torch.fft.rfft2(noise)
    spectrum = torch.fft.rfft2(field).abs() * phase / phase.abs().clamp_min(1e-20)
    return torch.fft.irfft2(spectrum, s=field.shape[-2:])


def shuffled(field, rng):
    order = torch.rand(field.shape, generator=rng, device=field.device).flatten(1).argsort(1)
    return field.flatten(1).gather(1, order).view_as(field)
