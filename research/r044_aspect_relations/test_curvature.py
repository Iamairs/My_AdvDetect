"""Arithmetic checks for the finite differences, independent of detections."""
import numpy as np

from curvature import energies
from settings import CENTERS, SITES


def test_affine_cancelled_including_neighboring_centers():
    y, x = np.asarray(SITES).T
    a = np.column_stack((3 + 2 * x - y, 4 * x + 7 * y))[None, :, :]
    np.testing.assert_array_equal(energies(a), np.zeros((1, len(CENTERS))))


def test_impulse_energy_and_common_logit_offset():
    a = np.zeros((1, len(SITES), 2))
    a[0, 0] = (2, -2)
    np.testing.assert_array_equal(energies(a), [[4, 0.25, 0.25, 0.25, 0.25]])
    shifted = a + np.arange(len(SITES))[None, :, None]
    np.testing.assert_allclose(energies(shifted, logits=True), energies(a))


def test_direction_and_first_order_bound():
    a = np.random.default_rng(16).normal(size=(5, len(SITES), 6))
    result = energies(a)
    for j, (dy, dx) in enumerate(CENTERS):
        samples = [SITES.index((dy + u, dx + v)) for u, v in CENTERS[1:]]
        diff = a[:, j, None] - a[:, samples]
        np.testing.assert_allclose(result[:, j], np.mean(diff.mean(1) ** 2, axis=1))
        assert np.all(result[:, j] <= (diff**2).mean((1, 2)) + 1e-12)
