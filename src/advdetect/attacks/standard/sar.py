"""Auditable image-domain SRAW adapter from the authors' public implementation.

This is a spatial threat, NOT an additive Linf attack or a physical experiment.
Each image owns its control-point displacement, independent of minibatch size.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def tps_grid(height, width, displacement, align_corners=False):
    mh, mw, _ = displacement.shape
    dtype, device = displacement.dtype, displacement.device
    yy, xx = torch.meshgrid(torch.linspace(-1 + 1/mh, 1 - 1/mh, mh, device=device, dtype=dtype),
                            torch.linspace(-1 + 1/mw, 1 - 1/mw, mw, device=device, dtype=dtype), indexing='ij')
    boundary = displacement.new_tensor([[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]])
    source = torch.cat([torch.stack([xx, yy], -1).reshape(-1, 2), boundary])
    target = source + torch.cat([displacement.reshape(-1, 2), torch.zeros_like(boundary)])
    # Keep the author's batch-of-one linear algebra and CPU-created output
    # linspaces. Algebraically equivalent unbatched solves / CUDA linspaces
    # differ at ~1e-7; bilinear sampling has piecewise input gradients, so those
    # differences can change multi-step attack trajectories substantially.
    source, target = source[None], target[None]
    def kernel(a, b):
        d2 = (a[:, :, None, :] - b[:, None, :, :]).pow(2).sum(-1)
        return d2 * torch.log(d2 + 1e-9)
    count = source.shape[1]
    p = torch.ones(1, count, 3, device=device, dtype=dtype)
    p[:, :, 1:] = source
    system = displacement.new_zeros(1, count+3, count+3)
    system[:, :count, :count] = kernel(source, source)
    system[:, :count, count:] = p
    system[:, count:, :count] = p.permute(0, 2, 1)
    rhs = displacement.new_zeros(1, count+3, 2)
    rhs[:, :count] = target
    coefficients = torch.linalg.solve(system, rhs)
    # Upstream samples endpoint coordinates even with align_corners=False.
    grid = torch.ones(1, height, width, 2, device=device, dtype=dtype)
    grid[:, :, :, 0] = torch.linspace(-1, 1, width, dtype=dtype)
    grid[:, :, :, 1] = torch.linspace(-1, 1, height, dtype=dtype)[..., None]
    grid = grid.view(1, height*width, 2)
    affine = torch.ones(1, height*width, 3, device=device, dtype=dtype)
    affine[:, :, 1:] = grid
    mapped = affine @ coefficients[:, -3:] + kernel(grid, source) @ coefficients[:, :-3]
    return mapped.reshape(1, height, width, 2)


def sraw_one(model, image, label, config):
    mh, mw = int(config['mesh_height']), int(config['mesh_width'])
    radius = image.new_tensor([2/(mw-1), 2/(mh-1)]).expand(mh, mw, 2).clone()
    radius *= float(config['edge_noise_scale']) / 10.
    radius[mh//2, mw//2] = image.new_tensor([2/(mw-1), 2/(mh-1)]) * float(config['center_noise_scale'])
    noise = torch.randn(mh, mw, 2, device=image.device) * float(config['initial_std_scale']) * radius
    momentum = torch.zeros_like(noise)
    for _ in range(int(config['steps'])):
        with torch.enable_grad():
            noise = noise.detach().requires_grad_(True)
            warped = F.grid_sample(image, tps_grid(*image.shape[-2:], noise), align_corners=False, padding_mode='zeros')
            loss = F.cross_entropy(model(warped), label)
            gradient = torch.autograd.grad(loss, noise)[0]
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite SRAW control-point gradient')
        # Upstream recomputes the same deterministic transform num_warping
        # times. Reuse its gradient, preserving float32 summation order.
        repeats = int(config.get('num_warping', 1))
        if repeats < 1:
            raise ValueError('num_warping must be positive')
        aggregate = 0
        for _ in range(repeats):
            aggregate = aggregate + gradient
        gradient = aggregate / repeats
        momentum = float(config['decay']) * momentum + gradient / (gradient.abs().mean() + 1e-8)
        noise = (noise.detach() + float(config['rho']) * momentum).clamp(-radius, radius)
    with torch.no_grad():
        return F.grid_sample(image, tps_grid(*image.shape[-2:], noise), align_corners=False, padding_mode='zeros').clamp(0, 1), noise.detach()


def sraw(model, images, labels, config):
    values, maps = [], []
    for image, label in zip(images, labels):
        value, displacement = sraw_one(model, image[None], label[None], config)
        values.append(value)
        maps.append(displacement)
    return torch.cat(values).detach(), torch.stack(maps)
