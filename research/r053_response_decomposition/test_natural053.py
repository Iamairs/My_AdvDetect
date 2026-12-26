import unittest
import numpy as np

from natural053 import pair_values, resampled_rate


class NaturalTests(unittest.TestCase):
    def test_against_explicitly_repeated_pairs(self):
        a, b = np.array([1., 2., 3., 4.]), np.array([2., 3., 3.])
        i, j = np.array([0, 0, 2, 3]), np.array([0, 3, 3])
        weights = np.array([[1, 1, 1, 1], [1, 0, 2, 1], [0, 2, 1, 1], [0, 4, 0, 0]])
        mask = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, 0]], bool)
        actual = resampled_rate(pair_values(a, b), mask, i, j, weights)
        expected = []
        for w in weights:
            scores = [.5 + .5 * np.sign(a[p] - b[q])
                      for p in np.repeat(np.arange(len(i)), w[i])
                      for q in np.repeat(np.arange(len(j)), w[j]) if mask[p, q]]
            expected.append(np.mean(scores) if scores else np.nan)
        np.testing.assert_allclose(actual, expected, equal_nan=True)

    def test_no_eligible_pairs_is_missing(self):
        boot = resampled_rate(np.ones((1, 1)), np.zeros((1, 1), bool), np.array([0]),
                              np.array([0]), np.ones((4, 1)))
        self.assertTrue(np.isnan(boot).all())
