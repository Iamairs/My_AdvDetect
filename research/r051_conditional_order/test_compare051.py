"""Controls should use the identical pairs, calibration and predictions."""
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from ablate051 import magnitudes
from diagnose051 import maximum_edges, auc
from evaluate051 import thresholds, matched
from scores051 import score_batch
from split051 import split_test


class Comparison(unittest.TestCase):
    def test_extreme_direction(self):
        dz = np.array([[[0., -1., 0., 2.], [0., 3.5, -1., 3.], [1., -2., 0., .7]]])
        s, favored, opposed, ties = maximum_edges(dz, np.array([[.2, .1, .4]]), 0.)
        self.assertEqual(favored[0], 3)
        self.assertEqual(opposed[0], 2)
        self.assertEqual(ties[0], 1)
        self.assertAlmostEqual(s[0], .7/np.sqrt(3))

    def test_all_pairs(self):
        g = np.random.default_rng(491)
        z = g.standard_normal((6, 10))
        d = g.standard_normal((6, 11, 10))
        logits = g.standard_normal((6, 11))
        diff = g.standard_normal((6, 11))
        m = magnitudes(z, d)
        p = score_batch(z, d, logits, diff, .001, np.arange(11))
        weights = 1/(1+np.exp(np.sign(diff)*logits))
        val = maximum_edges(d, weights, .001)[0]
        np.testing.assert_allclose(val, p["corrected_max"])
        for i in range(len(z)):
            win = z[i].argmax()
            raw = [(u, d[i, :, u]-d[i, :, v]) for u in range(10) for v in range(10) if u != v]
            for suffix, selected in (("max", raw), ("winner", [(u, a) for u, a in raw if u == win])):
                self.assertAlmostEqual(m["mean_"+suffix][i], max(t.mean() for _, t in selected))
                self.assertAlmostEqual(m["student_"+suffix][i], max(t.mean()/t.std() for _, t in selected))

    def test_cutoff(self):
        normal = np.arange(811)
        a, b = thresholds({"m":normal}, "m")
        self.assertEqual(a, 771)
        self.assertEqual(b, 803)
        self.assertEqual((normal > a).sum(), 39)
        self.assertEqual((normal > b).sum(), 7)

    def test_match(self):
        a = {"success":np.array([True, True, False]), "pred":np.array([1, 0, 1]),
             "scene":np.array([2, 3, 4]), "gap":np.array([0., -.5, 0.]), "x":np.array([1., 2., 3.])}
        b = {"pred":np.array([1, 1, 1, 0]), "scene":np.array([2, 5, 6, 7]),
             "gap":np.array([0., -.51, -.1, 0.]), "x":np.array([2., 1., 0., 2.])}
        out = list(matched(a, {"pooled":b}, "sample", ["x"]))[0]
        self.assertEqual(out["pairs"], 2)
        self.assertEqual(out["matched"], 2)
        self.assertEqual(out["win"], .75)

    def test_ranking_ties(self):
        p, n = np.array([3, 3, 2]), np.array([1, 4, 3])
        self.assertAlmostEqual(auc(p, n), roc_auc_score([1, 1, 1, 0, 0, 0], np.r_[p, n]))

    def test_second_half_does_not_choose_direction(self):
        d = np.array([[[0., 1.], [0., 1.], [2., 0.], [2., 0.]]])
        sample = dict(pred=np.array([1]), label=np.array([0]), runner=np.array([0]))
        test, full, result = split_test(d, .5*np.ones((1, 4)), sample, np.array([True]))
        self.assertAlmostEqual(test[0], -1/np.sqrt(2))
        self.assertEqual(full[0], 0.)
        self.assertEqual(result["repeat_both"], 0.)
        self.assertEqual(result["positive"], 0.)


if __name__ == "__main__":
    unittest.main()
