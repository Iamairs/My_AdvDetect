"""Numerical tests with explicit tensor features and physically repeated scenes."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint048 import fit_kernel, score_kernel, coefficients
from compare048 import linear_fit, linear_score, Q
from evaluate048 import cut, threshold_map
from uncertainty048 import counts, draw_thresholds


class ConfirmationTests(unittest.TestCase):
    def test_primal_kernel(self):
        rng = np.random.default_rng(17)
        x, h = rng.normal(size=(17, 9)), rng.normal(size=(5, 9))
        z, w = rng.normal(size=(17, 4)), rng.normal(size=(5, 4))
        y, c = np.arange(17) % 4, w.argmax(1)
        def explicit(a, b):
            return (a[:, None, :]*b[:, :, None]).reshape(len(a), -1)
        for mode in ("soft", "ordered", "hard"):
            p, r = coefficients(z, mode), coefficients(w, mode)
            model = fit_kernel(x, p, y, Q["ridge"])
            ref = linear_fit(explicit(x, p), y)
            np.testing.assert_allclose(score_kernel(h, r, c, model),
                                       linear_score(explicit(h, r), c, ref), atol=1e-10)

    def test_onehot_limit(self):
        rng = np.random.default_rng(20)
        x, h = rng.normal(size=(35, 6)), rng.normal(size=(8, 6))
        p = np.tile([1., 0., 0.], (len(x), 1))
        r = coefficients(rng.normal(size=(8, 3)), "ordered")
        y, c = np.arange(len(x)) % 3, np.arange(len(h)) % 3
        model = fit_kernel(x, p, y, Q["ridge"])
        first = linear_score(r[:, :1]*h, c, linear_fit(x, y))
        rest = (h**2).sum(1)*(r[:, 1:]**2).sum(1)/Q["ridge"]
        np.testing.assert_allclose(first+rest, score_kernel(h, r, c, model), atol=1e-10)

    def test_recalibration_with_ties(self):
        rng = np.random.default_rng(123)
        w = rng.multinomial(8, np.full(8, 1/8), size=23)
        idx = np.arange(80) % 8
        z = rng.integers(0, 13, size=len(idx))
        t = draw_thresholds(z, idx, w, 0.05)
        values, ids = z[:37], idx[:37]
        num, den = counts(values, ids, w, t)
        for i, u in enumerate(w):
            ref = np.repeat(z, u[idx])
            expected = cut(ref, 0.05)
            self.assertEqual(t[i], expected)
            a = np.repeat(values, u[ids])
            self.assertEqual((a > expected).sum(), num[i])
            self.assertEqual(len(a), den[i])

    def test_separation(self):
        obs = dict(score=np.arange(60), fold=np.repeat([1, 2], 30), scene=np.arange(60))
        t = threshold_map(obs, "score", {1:2, 2:1}, 0.1)
        self.assertTrue(np.isnan(t[0]))
        self.assertEqual(t[1], 57)
        self.assertEqual(t[2], 27)
        obs["scene"][-1] = 0
        with self.assertRaises(ValueError):
            threshold_map(obs, "score", {1:2, 2:1}, 0.1)


if __name__ == "__main__":
    unittest.main()
