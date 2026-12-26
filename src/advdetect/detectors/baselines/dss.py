"""DSS observation and inference on a frozen classifier.

Algorithm 1 of Long, Lin and Yang, Adversarial Detection with a Dynamically Stable System.
The state before any repair is the observed input itself. No label, original clean counterpart,
or attack information is used to compute the features. This is an inference-only implementation
of the discrete mask algorithm, not a differentiable surrogate.
"""

from collections.abc import Callable

import torch
from torch import nn
from .dss_repair import combine, input_gradient, mask_from_gradient

NORMS = ("l2", "l1", "linf")
DOMAINS = ("pixels", "logits")
IMAGES = ("composed", "generated")


def _distances(a, b):
    d = (a - b).flatten(1)
    return torch.stack(
        [torch.linalg.vector_norm(d, ord=p, dim=1) for p in (2, 1, float("inf"))], dim=-1
    )


def observe(
    net: nn.Module,
    repair: nn.Module,
    images: torch.Tensor,
    *,
    loops: int,
    rate: float,
    mask_rule: str = "signed",
    random_mask: Callable | None = None,
):
    """Return [batch, step, domain, image, norm] plus diagnostics for downstream evaluation.

    Inputs have one channel and are scaled to [0,1]. Each iteration compares the full
    prediction and the hole-only composite against the *initial* image and its logits.
    Only the composite enters the subsequent iteration. A new prediction is used for CE.
    """
    if images.requires_grad:
        raise ValueError(
            "DSS observation is offline only. Input gradients through decisions are unsupported."
        )
    if net.training or repair.training:
        raise ValueError("classifier and inpainting model must be in evaluation mode")
    if (
        images.ndim != 4
        or images.shape[1] != 1
        or not images.is_floating_point()
        or len(images) == 0
    ):
        raise ValueError("expected a nonempty N x 1 x H x W floating-point batch")
    if loops < 1 or not 0 < rate < 1 or mask_rule not in ("signed", "random", "fixed"):
        raise ValueError("invalid DSS settings")
    if mask_rule == "random" and random_mask is None:
        raise ValueError("a reproducible random mask source is required")
    with torch.inference_mode(False), torch.no_grad():
        x0 = images.clone() if torch.is_inference(images) else images
        if not torch.isfinite(x0).all() or x0.min() < 0 or x0.max() > 1:
            raise ValueError("DSS expects finite input in [0,1]")
        x = x0
        if mask_rule == "random":
            z0 = net(x0)
        else:
            z0, grad = input_gradient(net, x0)
        rows, logits, masks, coverage = [], [], [], []
        kept = torch.ones_like(x0)
        for step in range(loops):
            if mask_rule == "random":
                mask = random_mask(step, x)
            elif mask_rule == "signed" or step == 0:
                mask = mask_from_gradient(grad, rate)
            generated = repair(x * mask, mask).clamp(0, 1)
            x = combine(x, generated, mask)
            if mask_rule == "signed" and step + 1 < loops:
                z, grad = input_gradient(net, x)
            else:
                z = net(x)
            zg = net(generated)
            pixel = torch.stack([_distances(x, x0), _distances(generated, x0)], dim=1)
            logit = torch.stack([_distances(z, z0), _distances(zg, z0)], dim=1)
            rows.append(torch.stack([pixel, logit], dim=1))
            logits.append(torch.stack([z, zg], dim=1))
            masks.append((1 - mask).flatten(1).sum(1))
            kept = kept * mask
            coverage.append((1 - kept).flatten(1).sum(1))
        return dict(
            features=torch.stack(rows, 1),
            initial=z0,
            logits=torch.stack(logits, 1),
            holes=torch.stack(masks, 1),
            coverage=torch.stack(coverage, 1),
        )


class DSSMonitor(nn.Module):
    """Frozen logistic readout of standardized full trajectories, with explicit class order."""

    def __init__(self, net, repair, *, loops, rate, norm, intercept, coefficient, mean, scale):
        super().__init__()
        self.net = net
        self.repair = repair
        self.loops = loops
        self.rate = rate
        self.norm = NORMS.index(norm)
        self.intercept = float(intercept)
        for k, v in [("coefficient", coefficient), ("mean", mean), ("scale", scale)]:
            a = torch.as_tensor(v, dtype=torch.float64)
            if a.shape != (4 * loops,) or not torch.isfinite(a).all():
                raise ValueError(f"invalid {k}")
            self.register_buffer(k, a)
        if not torch.all(self.scale > 0):
            raise ValueError("invalid feature scale")

    def decision(self, images):
        track = observe(self.net, self.repair, images, loops=self.loops, rate=self.rate)
        x = track["features"][..., self.norm].flatten(1).double()
        return ((x - self.mean) / self.scale) @ self.coefficient + self.intercept

    def score(self, images):
        """Posterior for the training mixture. Larger means more anomalous."""
        return torch.sigmoid(self.decision(images))
