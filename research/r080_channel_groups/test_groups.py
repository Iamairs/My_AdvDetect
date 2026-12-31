"""Local tests use synthetic arrays only."""
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common80 import K, C, D, P, measurements, difference, calibrate
from eval80 import metrics
from fit80 import gate


class ChannelGroups(unittest.TestCase):
    def test_gradient_and_exact_capacity(self):
        gen = torch.Generator().manual_seed(5)
        z = torch.randn((D, K), generator=gen, requires_grad=True)
        g = gate(z, 0.5)
        self.assertTrue(torch.all((g == 0) | (g == 1)))
        self.assertTrue(torch.all(g.sum(0) == D // K))
        self.assertTrue(torch.all(g.sum(1) == 1))
        (g * torch.randn((D, K), generator=gen)).sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all() and z.grad.norm() > 0)

    def test_full_scores_and_energy(self):
        rng = np.random.default_rng(126)
        x = rng.random((17, D))
        w, b = rng.normal(size=(C, D)), rng.normal(size=C)
        groups = rng.permutation(np.repeat(np.arange(K), D // K))
        ratio, raw = difference(measurements(x, {"weight": w}), groups)
        z = np.stack([K * x[:, groups == j] @ w[:, groups == j].T + b for j in range(K)])
        mean = x @ w.T + b
        np.testing.assert_allclose(z.mean(0), mean, atol=1e-10)
        np.testing.assert_allclose((z - mean).var(axis=2).mean(0) * C, raw)
        ratio2, raw2 = difference(measurements(2 * x, {"weight": w}), groups)
        np.testing.assert_allclose(ratio2, ratio)
        np.testing.assert_allclose(raw2, raw * 4)

    def test_expected_variance_by_enumeration(self):
        rng = np.random.default_rng(12)
        v = rng.normal(size=(8, 3))
        s = v.sum(0)
        energies = [np.sum((K * v[list(ids)].sum(0) - s) ** 2)
                    for ids in itertools.combinations(range(len(v)), len(v) // K)]
        expected = (K - 1) * (len(v) * np.sum(v**2) - np.sum(s**2)) / (len(v) - 1)
        self.assertAlmostEqual(expected, np.mean(energies))

    def test_roc_ties_and_budget(self):
        n = np.repeat(np.arange(409), 2)
        pos = np.array([n[-41], n[-40], n[-1]])
        h = metrics(n, pos, n[-41])
        self.assertEqual(h["tp5"], 2)
        self.assertEqual(h["fp5"], math.floor(len(n) * P["alpha"]))
        self.assertAlmostEqual(h["auroc"], np.mean((pos[:, None] > n) + 0.5 * (pos[:, None] == n)))
        self.assertEqual(calibrate(np.arange(1, 410)), 390)


if __name__ == "__main__":
    unittest.main()
