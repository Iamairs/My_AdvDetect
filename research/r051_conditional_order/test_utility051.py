import unittest
import numpy as np
from scipy.special import expit

from utility051 import weight_controls, intersections
from diagnose051 import maximum_edges


class Controls(unittest.TestCase):
    def test_weights(self):
        rng = np.random.default_rng(1553)
        d = rng.normal(size=(4, 13, 3))
        l = rng.normal(size=(4, 13))
        diff = rng.integers(-1, 2, size=l.shape)
        diff[0] = 0
        w = expit(-np.sign(diff)*l) * (diff != 0)
        raw = maximum_edges(d, .5*(diff != 0), 0)[0]
        corrected = maximum_edges(d, w, 0)[0]
        v = weight_controls(raw, corrected, l, diff)
        for i in range(4):
            used = diff[i] != 0
            avg = w[i,used].mean() if i else 0
            self.assertAlmostEqual(v["weight_mean"][i], avg)
            const = maximum_edges(d[i:i+1], avg*used[None], 0)[0][0]
            self.assertAlmostEqual(v["image_weighted"][i], const)
            rescaled = w[i:i+1]/(2*avg) if avg else w[i:i+1]
            self.assertAlmostEqual(v["normalized_local"][i], maximum_edges(d[i:i+1], rescaled, 0)[0][0])

    def test_two_decisions(self):
        out = intersections([0,1,1,1,0], [1,0,1,0,0])
        self.assertEqual(out, dict(n=5, both=1, primary_only=2, reference_only=1, neither=1))


if __name__ == "__main__":
    unittest.main()
