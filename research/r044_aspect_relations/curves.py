"""Periodic per-class regression of channel summaries and agreement of inferred azimuths."""

from dataclasses import dataclass

import numpy as np

from settings import OPT
from relations import scramble

CFG = OPT["curves"]
GRID = np.arange(0, 360, CFG["step_deg"])
FLOOR = CFG["floor"]


def basis(deg, derivative=False, harmonics=CFG["harmonics"]):
    """Fourier terms and the analytic derivative per radian on the circle."""
    theta = np.deg2rad(np.asarray(deg).reshape(-1, 1))
    w = np.arange(1, harmonics + 1)
    if derivative:
        return np.column_stack(
            (np.zeros(len(theta)), -np.sin(theta * w) * w, np.cos(theta * w) * w)
        )
    return np.column_stack((np.ones(len(theta)), np.cos(theta * w), np.sin(theta * w)))


@dataclass
class Curve:
    coefficients: np.ndarray
    scale: float
    grid: np.ndarray
    grid_norm: np.ndarray

    @classmethod
    def fit(cls, az, values):
        y = values.astype(float)
        design = basis(az)
        penalty = np.eye(design.shape[1]) * CFG["ridge"]
        penalty[0, 0] = 0
        coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        scale = np.maximum(np.square(y - y.mean(0)).sum(1).mean(), FLOOR)
        grid = basis(GRID)
        norm = np.sum((grid @ coef) ** 2, axis=1)
        return cls(coef, float(scale), grid, norm)

    def errors(self, x):
        """Squared distances to all azimuths via the small Fourier basis."""
        x = x.astype(float, copy=False)
        distance = (
            np.einsum("ij,ij->i", x, x)[:, None]
            + self.grid_norm[None]
            - 2 * ((x @ self.coefficients.T) @ self.grid.T)
        )
        return np.maximum(distance, 0) / self.scale

    def known(self, x, az):
        delta = x - basis(az) @ self.coefficients
        tangent = basis(az, derivative=True) @ self.coefficients
        length = np.einsum("ij,ij->i", tangent, tangent)
        total = np.einsum("ij,ij->i", delta, delta)
        removed = np.einsum("ij,ij->i", delta, tangent) ** 2 / np.maximum(length, FLOOR)
        return total / self.scale, np.maximum(0, total - removed) / self.scale


def agreement(costs):
    """N x layers x angles. Excess cost if all layers have to use a shared angle."""
    return np.maximum(0, costs.mean(1).min(-1) - costs.min(-1).mean(1))


def angular_loss(deg, axial=False):
    a = np.deg2rad(deg) * (2 if axial else 1)
    i, j = np.triu_indices(deg.shape[1], k=1)
    return (1 - np.cos(a[:, i] - a[:, j])).mean(1)


def fit_library(refs, ref_az, groups):
    return {
        label: [Curve.fit(ref_az[groups == label], r[groups == label]) for r in refs]
        for label in np.unique(groups)
    }


def evaluate(library, raw, order, az, *, simple=False, null=False):
    n = len(az)
    fields = ["curve_gap", "curve_tangent"]
    if not simple and not null:
        fields += [
            "curve_cos",
            "curve_axis",
            "curve_axis_gap",
            "curve_known",
            "curve_best",
            "curve_free",
            "curve_top2",
            "curve_pooled",
        ]
    out = {k: np.full(n, np.nan) for k in fields}
    angles = np.empty((n, 3), dtype=np.int16)
    common = np.empty(n, dtype=np.int16)
    for label, curves in library.items():
        idx = np.flatnonzero(order[:, 0] == label)
        for start in range(0, len(idx), 512):
            i = idx[start : start + 512]
            costs = np.stack([c.errors(x[i]) for c, x in zip(curves, raw, strict=True)], 1)
            angles[i] = GRID[costs.argmin(-1)]
            common[i] = GRID[costs.mean(1).argmin(-1)]
            out["curve_gap"][i] = agreement(costs)
            known = np.stack([c.known(x[i], az[i]) for c, x in zip(curves, raw, strict=True)])
            out["curve_tangent"][i] = known[:, 1, :].mean(0)
            if simple or null:
                continue
            out["curve_known"][i] = known[:, 0, :].mean(0)
            out["curve_best"][i] = costs.mean(1).min(-1)
            out["curve_free"][i] = costs.min(-1).mean(1)
            out["curve_cos"][i] = angular_loss(angles[i])
            out["curve_axis"][i] = angular_loss(angles[i], axial=True)
            a, b = np.split(costs, 2, axis=2)
            out["curve_axis_gap"][i] = agreement(np.minimum(a, b))
    if not simple and not null:
        # Require a common angular axis, allowing independently supported classes at each layer.
        # Compare with choosing whichever of the two predicted classes gives a smaller gap.
        for start in range(0, n, 512):
            s = slice(start, start + 512)
            pool = np.full((len(order[s]), 3, len(GRID)), np.inf)
            second = np.full(len(pool), np.inf)
            for label, curves in library.items():
                costs = np.stack([c.errors(x[s]) for c, x in zip(curves, raw, strict=True)], 1)
                np.minimum(pool, costs, out=pool)
                i = order[s, 1] == label
                second[i] = agreement(costs[i])
            if not np.isfinite(second).all():
                raise ValueError("Missing predicted class curve")
            out["curve_top2"][s] = np.minimum(out["curve_gap"][s], second)
            out["curve_pooled"][s] = agreement(pool)
    return out, angles, common


def scores(raw, refs, ref_az, groups, order, az, *, simple=False):
    library = fit_library(refs, ref_az, groups)
    out, angles, common = evaluate(library, raw, order, az, simple=simple)
    details = dict(recovered=angles, shared=common)
    if not simple:
        for cls, curves in library.items():
            for j, curve in enumerate(curves):
                details[f"coef_{cls}_{j}"] = curve.coefficients
                details[f"scale_{cls}_{j}"] = curve.scale
        for seed in OPT["relations"]["permute_seeds"]:
            other = fit_library(refs, scramble(ref_az, groups, seed), groups)
            null, _, _ = evaluate(other, raw, order, az, null=True)
            for key, z in null.items():
                out[f"{key}_null_{seed}"] = z
    return out, details
