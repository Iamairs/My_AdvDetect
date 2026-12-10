"""Check calibration and equal-FPR comparison at ties and unseen tail values."""
import unittest

import numpy as np

from research.r028_layer_information.ig_fusion import alarms, fit_mapping, map_values, partitions, same_fpr_rule


class IGFusionTests(unittest.TestCase):
    def test_exact_budget_with_boundary_ties(self):
        clean = np.r_[np.zeros(90), np.ones(10)]
        boundary, fraction, budget, tied = same_fpr_rule(clean, .05)
        self.assertEqual((boundary, fraction, budget, tied), (1., .5, 5, 10))
        self.assertEqual(alarms(clean, boundary, fraction).sum(), 5)
        np.testing.assert_equal(alarms(np.array([0., 1., 2.]), boundary, fraction), [0., .5, 1.])

    def test_cdf_saturates_but_tail_preserves_order(self):
        mapping = fit_mapping(np.arange(100.), [.8, .95])
        cdf, tail = map_values(np.array([100., 110., 120.]), mapping)
        np.testing.assert_equal(cdf, np.ones(3))
        self.assertTrue(np.all(np.diff(tail) > 0))

    def test_tail_is_continuous_at_join_and_monotone(self):
        mapping = fit_mapping(np.linspace(.1, 2., 100), [.8, .95])
        high = mapping['high']
        _, joined = map_values(np.array([high - 1e-9, high, high + 1e-9]), mapping)
        self.assertLess(np.ptp(joined), 1e-6)
        _, scores = map_values(np.linspace(-1., 20., 1000), mapping)
        self.assertTrue(np.all(np.diff(scores) >= 0))

    def test_all_identical_normal_scores(self):
        mapping = fit_mapping(np.zeros(100), [.8, .95])
        cdf, tail = map_values(np.array([0., 1.]), mapping)
        np.testing.assert_equal(cdf, [1., 1.])
        self.assertTrue(np.isfinite(tail).all())
        self.assertGreater(tail[1], tail[0])

    def test_scene_partitions_and_exact_test_coverage(self):
        scenes = np.repeat(np.arange(90), 3)
        labels = np.repeat(np.arange(90) % 10, 3)
        coverage = np.zeros(len(labels))
        for fit, cal, test in partitions(labels, scenes, 5721):
            self.assertFalse(set(scenes[fit]) & set(scenes[cal]))
            self.assertFalse(set(scenes[fit]) & set(scenes[test]))
            self.assertFalse(set(scenes[cal]) & set(scenes[test]))
            coverage[test] += 1
        np.testing.assert_equal(coverage, np.ones(len(labels)))


if __name__ == '__main__':
    unittest.main()
