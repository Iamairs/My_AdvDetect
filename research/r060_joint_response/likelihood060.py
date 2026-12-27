"""The 18-dimensional head is assessed via the marginal bivariate response of every class pair."""
import numpy as np

from model060 import K, N, T, check

L, R = np.triu_indices(K, 1)
P = len(L)


def center(y):
    return y - y.mean(-1, keepdims=True)


def gaps(y):
    return y[..., L] - y[..., R]


def pairs(y, mean, cov):
    """Return [sample, 45, 2] errors and standard deviations, plus 45 correlations."""
    err = gaps(np.asarray(y, float) - mean).transpose(0, 2, 1)
    # Apply the same pair contrast to both axes of each class-class block.
    blocks = np.asarray(cov, float).reshape(-1, 2, K, 2, K).transpose(0, 1, 3, 2, 4)
    reduced = blocks[..., L, L] + blocks[..., R, R] - blocks[..., L, R] - blocks[..., R, L]
    reduced = np.moveaxis(reduced, -1, 1)
    variance = reduced.diagonal(axis1=2, axis2=3)
    check((variance > 0).all(), "nonpositive pair variance")
    std = np.sqrt(variance)
    rho = reduced[..., 0, 1] / std.prod(-1)
    check(np.isfinite(rho).all() and np.max(np.abs(rho)) < 1, "nonpositive pair covariance")
    return np.concatenate([err, np.broadcast_to(std, err.shape),
                           np.broadcast_to(rho[..., None], (*err.shape[:2], 1))], axis=-1)


def swap_corr(p, rho):
    q = p.copy()
    q[..., 4] = rho
    return q


def pair_nll(p):
    a, b, s, t, r = np.moveaxis(p, -1, 0)
    x, y = a / s, b / t
    det = 1 - r**2
    return np.log(2*np.pi*s*t) + 0.5*np.log(det) + 0.5*(x*x + (y-r*x)**2 / det)


def ridge_fit(x, y):
    """Use one affine transform for the two group roles, with an unpenalized intercept."""
    a = x.reshape(-1, x.shape[-1]).astype(float)
    b = center(y.astype(float)).reshape(-1, K)
    mu, std, bias = a.mean(0), a.std(0).clip(min=N["feature_floor"]), b.mean(0)
    h = (a - mu) / std
    reg = T["ridge_per_row"] * len(a)
    weights = np.linalg.solve(h.T @ h + reg*np.eye(h.shape[1]), h.T @ (b - bias))
    return dict(offset=mu, scale=std, bias=bias, beta=weights)


def ridge_predict(x, model):
    return (x - model["offset"]) / model["scale"] @ model["beta"] + model["bias"]


def symmetric_cov(res):
    # Include the reversed assignment so arbitrary A/B names cannot affect a fixed control.
    a = np.concatenate([res, res[:, ::-1]], axis=0).reshape(-1, 2*K)
    return np.cov(a.T) + T["cov_floor"] * np.eye(2*K)


def reference(design, y, means, cov, regression):
    """Normal training chips only. Estimate one fixed correlation per pair after scaling."""
    centered = center(y.astype(float))
    linear = ridge_predict(design, regression)
    const = centered.reshape(-1, K).mean(0)
    p = pairs(y, means, cov)
    z = p[..., :2] / p[..., 2:4]
    z = z - z.mean(axis=(0, 2), keepdims=True)
    corr = z.prod(-1).mean(0) / (z**2).mean((0, 2))
    return dict(**regression, rho=corr.clip(-T["corr_limit"], T["corr_limit"]),
                linear_cov=symmetric_cov(centered-linear), base=const,
                constant_cov=symmetric_cov(centered-const))


def compare(y, features, outputs, ref):
    pn = pairs(y, outputs["mean"], outputs["cov"])
    return dict(network=pn, fixed=swap_corr(pn, ref["rho"]), independent=swap_corr(pn, 0),
                shuffled=pairs(y, outputs["alt_mean"], outputs["alt_cov"]),
                linear=pairs(y, ridge_predict(features, ref), ref["linear_cov"]),
                constant=pairs(y, ref["base"], ref["constant_cov"]))
