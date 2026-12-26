"""Single-channel partial convolutions and the signed disruption rule for DSS (Long et al.)."""

import torch
from torch import nn
from torch.nn import functional as F


class Partial(nn.Module):
    """One spatial validity map per input block. Sum valid counts across channels."""

    def __init__(self, before, after, k=3, stride=1, kind="down"):
        super().__init__()
        self.conv = nn.Conv2d(before, after, k, stride, k // 2, bias=kind == "last")
        self.post = (
            nn.Identity()
            if kind == "last"
            else nn.Sequential(
                nn.BatchNorm2d(after), nn.ReLU() if kind == "down" else nn.LeakyReLU(0.2)
            )
        )
        self.register_buffer("ones", torch.ones(1, 1, k, k), persistent=False)
        self.stride = stride
        self.padding = k // 2
        self.total = k * k * before

    def forward(self, *items):
        """Each item pairs features with binary mask 1 for known pixels."""
        valid = sum(mask * feat.shape[1] for feat, mask in items)
        count = F.conv2d(valid, self.ones, stride=self.stride, padding=self.padding)
        updated = (count > 0).to(count.dtype)
        parts = [feat * mask for feat, mask in items]
        x = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
        out = F.conv2d(x, self.conv.weight, stride=self.stride, padding=self.padding)
        y = out * (self.total / count.clamp_min(1))
        if self.conv.bias is not None:
            y = y + self.conv.bias[None, :, None, None]
        return self.post(y * updated) * updated, updated


class Repair(nn.Module):
    """U-Net using the same partial convolution in every encoder and decoder block."""

    def __init__(self, cfg):
        super().__init__()
        widths = [1, *cfg["channels"]]
        self.mean = cfg["input_mean"]
        self.std = cfg["input_std"]
        self.down = nn.ModuleList(
            [
                Partial(a, b, 5 if i < 2 else 3, 2)
                for i, (a, b) in enumerate(zip(widths, widths[1:]))
            ]
        )
        self.up = nn.ModuleList(
            [
                Partial(widths[i] + widths[i - 1], widths[i - 1], kind="last" if i == 1 else "up")
                for i in range(len(widths) - 1, 0, -1)
            ]
        )

    def forward(self, x, mask):
        state = ((x - self.mean) / self.std, mask)
        skips = []
        for layer in self.down:
            skips.append(state)
            state = layer(state)
        for layer, skip in zip(self.up, reversed(skips)):
            expand = tuple(F.interpolate(t, size=skip[0].shape[-2:], mode="nearest") for t in state)
            state = layer(expand, skip)
        return state[0] * self.std + self.mean


def input_gradient(net, x):
    """Cross-entropy with the current top label. log1p avoids losing the small top gradient."""
    with torch.enable_grad():
        view = x.detach().requires_grad_(True)
        z = net(view)
        winner = z.detach().argmax(1, keepdim=True)
        full = z.double()
        diff = full - full.gather(1, winner)
        tail = diff.scatter(1, winner, -torch.inf).exp().sum(1)
        grad = torch.autograd.grad(torch.log1p(tail).sum(), view)[0]
    return z.detach(), grad.detach()


def mask_from_gradient(g, rate):
    # One-based empirical order statistic, all ties at threshold are holes.
    import math

    x = g.flatten(1)
    k = math.ceil(rate * x.shape[1])
    tau = x.kthvalue(k, dim=1, keepdim=True).values
    return (x > tau).to(g.dtype).view_as(g)


def combine(x, generated, mask):
    return x * mask + generated * (1 - mask)
