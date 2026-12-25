import unittest
import numpy as np
from scipy.special import expit

from utility051 import weight_controls, intersections
from diagnose051 import maximum_edges
from source051 import majority_bound
from common051 import P, TAGS
from evaluate051 import check
from diagnostic051 import constrained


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

    def test_common_false_alarm_cap(self):
        pos = {"p":np.array([3,4,5,6])}
        neg = {"x":np.array([2,3,3,9]), "y":np.array([1,4,5,5])}
        cutoff, fp, tp, group = constrained(neg, pos, .25)
        self.assertEqual(cutoff, 5)
        self.assertEqual(fp, {"x":.25, "y":0})
        self.assertEqual(tp["p"], .25)
        self.assertEqual(group, "y")

    def test_class_identity_bound(self):
        groups = np.array([[0,2],[0,3],[0,3],[1,0],[1,0],[1,2]])
        y = np.array([4,2,2,5,5,4])
        self.assertEqual(majority_bound(groups[:, :1], y), 4)
        self.assertEqual(majority_bound(groups, y), 6)
        self.assertEqual(majority_bound(groups[:0], y[:0]), 0)

    def test_screen_and_held_do_not_mix(self):
        base = dict(ids=np.arange(2), scene=np.array(["s1", "s2"]), label=np.array([1, 2]),
                    fold=np.full(2, P["held_fold"]), historical_pred=np.array([1, 2]))
        cal = dict(scene=np.array(["s3"]), fold=np.array([P["calibration_fold"]]))
        sample = dict(base, historical_pred=np.array([2, 1]), success=np.array([True, True]))
        items = {"normal":base, "calibration":cal, **{t:sample for t in TAGS}}
        check(items, P["held_fold"])
        with self.assertRaises(ValueError):
            check(items)
        cal["scene"][0] = "s2"
        with self.assertRaises(ValueError):
            check(items, P["held_fold"])


if __name__ == "__main__":
    unittest.main()
