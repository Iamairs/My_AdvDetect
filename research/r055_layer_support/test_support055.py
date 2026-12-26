"""Synthetic fixtures. No images, weights, archive or GPU access is required."""

import unittest
import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.metrics import roc_auc_score
from sklearn.covariance import LedoitWolf

from ablate055 import split_energy
from intervals055 import weighted_cuts, weighted_rate
from joint055 import conditional_distance
from path055 import score, segment, scale_on_normal, center
from report055 import readouts, align, KEY
from screen055 import threshold, auc


class Geometry(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(177)
        self.a = g.normal(size=(48, 10))
        self.b = g.normal(size=self.a.shape)

    def test_intersection(self):
        a = np.array([[5, 4, 0], [1, 1, 0], [1, 0, -1], [1, 0, -1]], float)
        b = np.array([[0, 9, 10], [0, 2, 1], [1, 1, 0], [3, 1, 2]], float)
        _, t, j = segment(a, b, 1.0)
        np.testing.assert_allclose(t, [0.1, 0, 1, 1])
        self.assertNotEqual(b[0].argmax(), j[0])
        self.assertEqual(j[0], 1)
        self.assertTrue(np.isfinite(score(a, b, 1)).all())

    def test_independent_binary_search(self):
        left, right = self.a, 1.6 * self.b
        _, t, _ = segment(left, self.b, 1.6)
        for a, b, v in zip(left, right, t, strict=True):
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if ((1 - mid) * a + mid * b).argmax() == a.argmax():
                    lo = mid
                else:
                    hi = mid
            self.assertAlmostEqual(v, lo, places=12)

    def test_score_units(self):
        a, b = self.a, self.b
        scale = scale_on_normal(a, b)
        ref = score(a, b, scale)
        offsets = np.arange(len(a))[:, None]
        ns = scale_on_normal(a + offsets, 3 * b - offsets)
        np.testing.assert_allclose(ns * 3, scale)
        np.testing.assert_allclose(ref, score(a + offsets, 3 * b - offsets, ns))
        np.testing.assert_allclose(ref, readouts(a, b, scale)[KEY])
        np.testing.assert_allclose(score(a, a, 1), 0.0)

    def test_log_odds_geometry(self):
        a, b = self.a, self.b * 1.2
        e, t, _ = segment(a, b, 1.0)
        p = log_softmax(a, axis=1)
        q = log_softmax(b, axis=1)
        pair = (p - q)[:, :, None] - (p - q)[:, None, :]
        np.testing.assert_allclose((pair**2).mean((1, 2)) / 2, e)
        top, rest = split_energy(center(a) - center(b), a.argmax(1))
        np.testing.assert_allclose(top + rest, e)
        y = a.argmax(1)
        for i in range(len(a)):
            others = np.delete((a - b)[i], y[i])
            self.assertAlmostEqual(rest[i], others.var() * len(others) / len(a[i]))

    def test_pid_indices(self):
        a = np.array([[3.0, 0.0, 2.0, 1.0]])
        b = np.array([[0.0, 4.0, 1.0, 2.0]])
        v = readouts(a, b, 1)
        p, q = softmax(a[0]), softmax(b[0])
        self.assertAlmostEqual(np.exp(-v["pid"][0]), q[0])
        self.assertAlmostEqual(v["pid2"][0], p[0] - q[0])
        self.assertAlmostEqual(v["pid3"][0], abs(p - q)[[0, 2, 3]].sum())
        self.assertAlmostEqual(v["pid4"][0], abs(p - q).sum())

    def test_conditional_against_schur(self):
        a, b = self.a, self.b
        model = LedoitWolf().fit(np.c_[a, b + a])
        z = np.c_[b, a]
        k = a.shape[1]
        out = conditional_distance(z, model, model.mahalanobis(z))
        eye = np.eye(k)
        rot = np.block([[eye / 2, eye / 2], [eye, -eye]])
        cov = rot @ model.covariance_ @ rot.T
        coef = np.linalg.solve(cov[:k, :k], cov[:k, k:])
        schur = cov[k:, k:] - cov[k:, :k] @ coef
        r = (z - model.location_) @ rot.T
        err = r[:, k:] - r[:, :k] @ coef
        np.testing.assert_allclose(out, (np.linalg.solve(schur, err.T).T * err).sum(1))


class Statistics(unittest.TestCase):
    def test_strict_threshold(self):
        self.assertEqual(threshold(np.arange(1, 812)), 772)
        self.assertEqual(threshold(np.arange(1, 812), 0.01), 804)
        scores = np.r_[np.zeros(95), np.ones(5)]
        self.assertEqual((scores > threshold(scores)).sum(), 0)

    def test_duplicated_scenes(self):
        scores = np.array([1.0, 2.0, 2.0, 0.0, 2.0, 3.0, 1.0, 5.0, 2.0, 2.0])
        weights = np.array([[2, 2, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2, 2, 2, 0, 0]])
        cuts = weighted_cuts(scores, weights, 0.25)
        rates = weighted_rate(scores + 0.5, weights, cuts)
        for i, w in enumerate(weights):
            x = np.repeat(scores, w)
            self.assertEqual(cuts[i], threshold(x, 0.25))
            self.assertEqual(rates[i], ((x + 0.5) > cuts[i]).mean())

    def test_reorder_and_reject(self):
        data = dict(
            ids=np.array([4, 6, 11]),
            label=np.array([1, 2, 2]),
            scene=np.array(["a", "b", "b"]),
            fold=np.full(3, 2),
        )
        sub = {k: v[[2, 0]] for k, v in data.items()}
        np.testing.assert_array_equal(align(data, sub), [2, 0])
        for key, bad in [
            ("scene", ["a", "b"]),
            ("label", [1, 1]),
            ("ids", [11, 11]),
            ("ids", [5, 4]),
            ("ids", [11, 12]),
        ]:
            with self.assertRaises(ValueError):
                align(data, {**sub, key: np.array(bad)})

    def test_auc_including_ties(self):
        a = np.array([0.0, 0.3, 1.0, 1.0])
        b = np.array([0.3, 0.3, 1.0])
        self.assertAlmostEqual(auc(a, b), roc_auc_score([1] * len(a) + [0] * len(b), np.r_[a, b]))


if __name__ == "__main__":
    unittest.main()
