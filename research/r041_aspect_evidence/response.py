"""One-step consistency diagnostics on five evaluations of a frozen classifier."""

from pathlib import Path
import numpy as np
import yaml
from scipy.special import softmax
from common import EPS
from evidence import norm, dot, fusion

PARAM = Path(__file__).with_suffix(".yaml")
CFG2 = yaml.safe_load(PARAM.read_text("utf8"))
R = CFG2["ablation"]


def zero_mean(z):
    return z - z.mean(-1, keepdims=True)


def changestats(base, views, scale, reference):
    """base is B x C logits. views is B x 4 x C. scale prefix is clean and disjoint."""
    base = base.astype(float)
    views = views.astype(float)
    q = zero_mean(base)
    w = zero_mean(views)
    avg = w.mean(1)
    delta = q - avg
    centered = norm(delta)
    spread = ((w - avg[:, None, :]) ** 2).sum(2).mean(1)
    a = np.maximum(norm(q), EPS)
    b = np.maximum(norm(avg), EPS)
    shape = 1 - np.clip(dot(q, avg) / np.sqrt(a * b), -1, 1)
    normalized = centered / (a + b + EPS)
    classes = q.argmax(1)
    other = avg.argmax(1)
    i = np.arange(len(q))
    # Which class wins under symmetric translations? A gap-based control needs no class label.
    disagreement = other != classes
    flip = (w.argmax(2) != classes[:, None]).mean(1)
    margin = -np.diff(np.sort(q)[:, -2:], axis=1)[:, 0]
    shift = (avg[i, other] - avg[i, classes]) + (q[i, classes] - q[i, other])
    delta0 = delta[:scale]
    cov = np.cov(delta0.T)
    # One unit of average noise variance limits weight on near-null class directions.
    lam = np.trace(cov) / (cov.shape[0] - 1)
    inv = np.linalg.inv(cov + (lam + R["ridge"]) * np.eye(len(cov)))
    residual = delta - delta0.mean(0)
    whitened = dot(residual, residual @ inv)
    # Subtracting the common class offset removes a logit change invisible to softmax.
    # A small denominator is regularized using disjoint ordinary views.
    coherent = centered / (spread + np.median(spread[:scale]) + EPS)
    vprior = np.median(b[:scale])
    regularized = centered / (b + vprior + EPS)
    result = dict(
        centered=centered,
        normalized=normalized,
        logit_angle=shape,
        whitened=whitened,
        contrast=shift,
        flip=flip,
        margin=margin,
        max_probability=-softmax(q, axis=1).max(1),
        overlap=disagreement.astype(float),
        ratio_centered=centered / (spread + EPS),
        scaled_angular=regularized,
        coherent=coherent,
        view_spread=spread,
        center_confidence=a,
        neighbor_confidence=b,
    )
    for k in ["coherent", "normalized", "centered", "whitened", "scaled_angular"]:
        result[k + "_geo"] = fusion(reference[R["geo_reference"]], result[k], scale)
        result[k + "_blind"] = fusion(reference[R["blind_reference"]], result[k], scale)
    return result
