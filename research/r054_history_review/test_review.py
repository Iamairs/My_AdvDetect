"""Tiny fixtures only. No dependency on research caches."""

import unittest

import numpy as np

from review import align, compare, paired_counts, resample


class HistoryReview(unittest.TestCase):
    def setUp(self):
        self.clean = dict(
            ids=np.array([1, 3, 7, 8]),
            label=np.array([2, 3, 4, 5]),
            pred=np.array([2, 3, 9, 5]),
            scene=np.array(["a", "b", "b", "c"]),
            fold=np.full(4, 2),
        )
        self.attack = {k: v[[0, 2, 3]].copy() for k, v in self.clean.items()}
        self.attack.update(
            pred=np.array([8, 2, 5]),
            historical_pred=np.array([8, 2, 3]),
            old_pred=np.array([8, 6, 3]),
            success=np.array([True, False, True]),
        )

    def test_success(self):
        i, w, ok = align(self.clean, self.attack)
        np.testing.assert_array_equal(i, [0, 2, 3])
        np.testing.assert_array_equal(w, [False, True, False])
        np.testing.assert_array_equal(ok, [True, False, False])

    def test_different_error_rejected(self):
        self.attack["old_pred"][0] = 4
        with self.assertRaises(ValueError):
            align(self.clean, self.attack)

    def test_swapped_scene_rejected(self):
        self.attack["scene"][0] = "b"
        with self.assertRaises(ValueError):
            align(self.clean, self.attack)

    def test_same_score(self):
        scores = compare(np.array([1, 2]), np.array([1, 2, 3]))
        np.testing.assert_allclose(scores, [[0.5, 0, 0], [1, 0.5, 0]])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            compare(np.array([1, np.nan]), np.array([1, 0]))

    def test_scene_weights(self):
        pairs = np.array([[1, 0], [0.5, 0], [1, 1]])
        w = np.array([[1.0, 1.0], [2.0, 1.0], [0.0, 2.0]])
        ps, ns = np.array([0, 0, 1]), np.array([0, 1])
        actual = resample(pairs, ps, ns, w)
        for j, row in enumerate(w.astype(int)):
            expanded = np.repeat(np.repeat(pairs, row[ps], axis=0), row[ns], axis=1)
            self.assertAlmostEqual(actual[j], expanded.mean())

    def test_overlap(self):
        a, b = np.array([True, True, False, False]), np.array([True, False, False, False])
        self.assertEqual(paired_counts(a, b), dict(both=1, first_only=1, second_only=0, neither=2))


if __name__ == "__main__":
    unittest.main()
