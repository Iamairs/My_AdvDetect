"""Agreement of centered class scores along the line joining two classifiers."""

from pathlib import Path

import numpy as np
import yaml
from scipy.special import log_softmax

Q = yaml.safe_load(Path(__file__).with_name("path.yaml").read_text(encoding="utf-8"))


def center(z):
    return z - z.mean(axis=1, keepdims=True)


def scale_on_normal(a, b):
    return float(np.linalg.norm(center(a.astype(float))) / np.linalg.norm(center(b.astype(float))))


def segment(a, b, scale):
    """Compare every competing class. A tie with a rising competitor has length zero."""
    a = center(a.astype(float))
    b = scale * center(b.astype(float))
    row = np.arange(len(a))
    y = a.argmax(1)
    left = a[row, y, None] - a
    right = b - b[row, y, None]
    # t solves (1-t)*left = t*right. No rival ever wins if both labels agree.
    cut = np.divide(left, left + right, out=np.ones_like(a), where=right > 0)
    return ((a - b) ** 2).mean(1), cut.min(1), cut.argmin(1)


def score(a, b, scale):
    energy, first, _ = segment(a, b, scale)
    return energy / np.maximum(first, Q["eps"])


def controls(a, b, scale):
    a, b = a.astype(float), b.astype(float)
    e, t, j = segment(a, b, scale)
    e0, t0, _ = segment(a, b, 1)
    j = b.argmax(1)
    y = a.argmax(1)
    i = np.arange(len(a))
    eps = Q["eps"]
    second = np.sort(a, axis=1)[:, -2:]
    delta = second[:, 1] - second[:, 0]
    energy = np.maximum(e, eps)
    nll = -log_softmax(b, axis=1)[i, y]
    main = -log_softmax(a, axis=1)[i, y]
    lead = b[i, j] - b[i, y]
    only_top = 1 + scale * lead / np.maximum(a[i, y] - a[i, j], eps)
    t = np.maximum(t, eps)
    v = (np.exp(log_softmax(a, axis=1)) - np.exp(log_softmax(b, axis=1))) * (a - b)
    return dict(
        energy_over_first=e / t,
        energy=e,
        first=1 - t,
        speed_over_first=np.sqrt(e) / t,
        support_ratio=np.log(energy) + lead / 2,
        pid=nll,
        confidence=main,
        fixed_product=np.log(energy) + nll,
        relative_margin=e / np.maximum(-np.expm1(-delta), eps) ** 2,
        kl=v.sum(1),
        no_scale=e0 / np.maximum(t0, eps),
        no_center=((a - scale * b) ** 2).mean(1) / t,
        label_only=e * only_top,
    )
