"""Compare local distances on identical frozen coordinates and candidate classes."""

import numpy as np
from scipy.spatial.distance import cdist
from assets import CFG


def circular(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def basis(ref, weights):
    center = weights @ ref
    _, s, v = np.linalg.svd((ref - center) * np.sqrt(weights[:, None]), full_matrices=False)
    energy = s**2
    rho = energy / (energy + energy.sum() / (CFG["neighbors"] - 1) + 1e-12)
    return center, v, rho


def locals_for_grid(state, scenes, shuffle=None):
    grid = CFG["grid"]
    count = CFG["neighbors"]
    az = state["az"].copy()
    rng = np.random.default_rng(shuffle)
    tables, stats = {}, []
    for cls in np.unique(state["groups"]):
        ids = np.flatnonzero(state["groups"] == cls)
        if shuffle is not None:
            az[ids] = rng.permutation(az[ids])
        for k in range(360 // grid):
            delta = circular(az[ids], grid * k)
            order = np.argsort(delta, kind="stable")[:count]
            w = np.exp(-0.5 * (delta[order] / CFG["bandwidth"]) ** 2)
            w /= w.sum()
            idx = ids[order]
            layers = []
            for l in range(3):
                r = state[f"lib{l}"][idx]
                layers.append(basis(r, w))
            tables[cls * (360 // grid) + k] = layers
            _, inv = np.unique(scenes[idx], return_inverse=True)
            stats.append(
                dict(
                    cls=cls,
                    az=grid * k,
                    span=delta[order[-1]],
                    scenes=len(np.unique(inv)),
                    effective_images=1 / (w @ w),
                    effective_scenes=1 / np.sum(np.bincount(inv, weights=w) ** 2),
                )
            )
    return tables, stats


def local(table, x, order, az):
    grid = CFG["grid"]
    n = 360 // grid
    keys = order * n + (np.rint(az / grid).astype(int) % n)[:, None]
    total = np.empty((*keys.shape, 3))
    removed = np.empty_like(total)
    # Sort once to avoid searching the full query batch for each class and angle.
    flat = keys.ravel()
    perm = np.argsort(flat)
    unique, start = np.unique(flat[perm], return_index=True)
    for key, idx in zip(unique, np.split(perm, start[1:])):
        i, j = np.unravel_index(idx, keys.shape)
        for l, (m, v, rho) in enumerate(table[key]):
            q = x[l][i] - m
            total[i, j, l] = (q * q).mean(1)
            removed[i, j, l] = (q @ v.T) ** 2 @ rho / q.shape[1]
    residual = np.maximum(total - removed, 0)
    best = residual.mean(2).argmin(1)
    ix = np.arange(len(best)), best
    return dict(
        soft=residual[ix].mean(1),
        distance=total.mean(2).min(1),
        top1=residual[:, 0].mean(1),
        second=best,
        raw=total[ix],
        discount=removed[ix],
        layers=residual,
    )


def blind_controls(state, x, order):
    """No query metadata. kNN and nearest training view use joint equal-layer distance."""
    est = np.empty(len(order))
    knn = np.empty(order.shape)
    md = np.zeros_like(knn)
    for cls in np.unique(order):
        i, j = np.where(order == cls)
        ids = np.flatnonzero(state["groups"] == cls)
        dist = np.zeros((len(i), len(ids)))
        for l, z in enumerate(x):
            r = state[f"lib{l}"][ids]
            dist += cdist(z[i], r, "sqeuclidean") / (3 * r.shape[1])
            center, v, rho = basis(r, np.full(len(ids), 1 / len(ids)))
            q = z[i] - center
            md[i, j] += np.maximum((q * q).sum(1) - (q @ v.T) ** 2 @ rho, 0) / (3 * r.shape[1])
        k = CFG["knn"]
        knn[i, j] = np.partition(dist, k - 1, axis=1)[:, :k].mean(1)
        est[i[j == 0]] = state["az"][ids[dist[j == 0].argmin(1)]]
    return est, knn.min(1), md.min(1)
