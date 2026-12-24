"""Finite differences on a cross of five centers using thirteen translations."""

import numpy as np

from settings import CENTERS, LEVELS, OFFSETS, OPT, SITES

EPS = OPT["curvature"]["floor"]


def energies(a, *, logits=False):
    """Row, site, channel -> mean squared four-neighbor residual at each center."""
    values = np.asarray(a, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != len(SITES):
        raise ValueError("Expected (image, site, channel) in the frozen 13-site order")
    if logits:
        values = values - values.mean(axis=-1, keepdims=True)
    difference = values[:, :len(CENTERS)] - values[:, OFFSETS].mean(axis=2)
    return np.mean(np.square(difference), axis=-1)


def scores(pack):
    output = {}
    for key in LEVELS:
        matrix = pack["energy_" + key]
        output["curvature_" + key] = matrix[:, 0]
        if key in ("late", "logits"):
            suffix = "" if key == "late" else "_out"
            peak = matrix.max(axis=1)
            output["curvature_peak" + suffix] = peak
            output["curvature_mean" + suffix] = matrix.mean(axis=1)
            output["curvature_focus" + suffix] = peak / np.maximum(matrix.sum(axis=1), EPS)
    # A first-order control on the exact same raw channels and five views.
    output["first_late"] = pack["first_late"]
    return output
