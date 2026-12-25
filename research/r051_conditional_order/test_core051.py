"""Analytic checks for order masking, per-query changes and centered votes."""
import unittest

import numpy as np
import torch

from capture051 import coordinates, swaps
from common051 import Q, T, representatives
from order051 import features, offsets
from scores051 import score_batch


class Core(unittest.TestCase):
    def test_grid(self):
        c = coordinates(max(Q["counts"]))
        self.assertEqual(np.unique(c).size, c.size)
        np.testing.assert_array_equal(coordinates(256), c[:256])
        r, s = np.divmod(c, Q["side"])
        self.assertTrue(np.all(np.diff(r, axis=1)+np.diff(s, axis=1) == 1))
        self.assertTrue(all(x.min() >= Q["border"] and x.max() < Q["side"]-Q["border"]
                            for x in (r, s)))
        self.assertEqual(np.unique(c[:, 1]-c[:, 0]).size, 2)

    def test_single_swap(self):
        x = torch.arange(256).reshape(1, 16, 16)
        coords = torch.tensor([[83, 84], [92, 108], [65, 66]])
        y = swaps(x, coords)
        for j, (a, b) in enumerate(coords.tolist()):
            expected = x.flatten().clone()
            expected[a], expected[b] = x.flatten()[b], x.flatten()[a]
            self.assertTrue(torch.equal(expected, y[j].flatten()))
        self.assertTrue(torch.equal(x.flatten(), torch.arange(256)))

    def test_blind_order(self):
        # Include a vertical pair in another image. The same values reversed must give bitwise
        # identical features with the opposite sign label, not a blurred estimate of the label.
        x = torch.rand((2, 1, 16, 16), generator=torch.Generator().manual_seed(3))
        coords = torch.tensor([[85, 86], [119, 135]])
        tab = offsets(T["radius"], 16)
        ids = torch.arange(2)
        y = torch.stack([swaps(a, b[None])[0] for a, b in zip(x, coords)])
        f, d = features(x, ids, coords, tab)
        g, e = features(y, ids, coords, tab)
        self.assertTrue(torch.equal(f, g))
        self.assertTrue(torch.equal(d, -e))
        self.assertTrue(torch.equal(d, x.flatten(1)[ids, coords[:, 0]] -
                                    x.flatten(1)[ids, coords[:, 1]]))

    def test_fixed_pair_center(self):
        # Two possible arrangements. In both, class 1 beats class 0.
        z = np.array([[1., 4.], [1., 3.]])
        dz = np.array([[[0., 1.]], [[0., -1.]]])
        p = .8
        logit = np.log(p/(1-p))*np.ones((2, 1))
        result = score_batch(z, dz, logit, np.array([[1.], [-1.]]), 0., np.arange(1))
        x = result["corrected_top2"]
        np.testing.assert_allclose(x, [.2, -.8])
        self.assertAlmostEqual(x @ np.array([p, 1-p]), 0)
        np.testing.assert_allclose(result["corrected_max"], abs(x))
        np.testing.assert_allclose(result["raw_top2"], [.5, -.5])

    def test_ties_and_scale(self):
        z = np.array([[2., 1., -4.]])
        d = np.array([[[.1, -.4, .2], [.2, .2, .2], [.002, 0., .003], [0., 0., 0.]]])
        scores = score_batch(z, d, np.zeros((1, 4)), np.array([[1., -1., 1., 0.]]),
                             .01, np.arange(4))
        self.assertAlmostEqual(scores["corrected_top2"][0], .25)
        self.assertEqual(scores["active"][0], 1)
        self.assertEqual(scores["positive"][0], 1)
        for suffix in ("top2", "winner", "max"):
            np.testing.assert_array_equal(scores["corrected_"+suffix], scores["raw_"+suffix])

    def test_signs_independent_of_magnitude(self):
        z = np.array([[1., 0.]])
        d = np.array([[[4., 0.], [4., 0.], [-1., 0.], [-1., 0.]]])
        e = np.array([[[1., 0.], [1., 0.], [2., 0.], [2., 0.]]])
        def calc(dz):
            return score_batch(z, dz, np.zeros((1, 4)), np.ones((1, 4)), 0., np.arange(4))
        self.assertEqual(calc(d)["drop"][0], calc(e)["drop"][0])
        self.assertEqual(calc(d)["corrected_max"][0], 0)
        self.assertEqual(calc(e)["corrected_max"][0], 1)

    def test_scene_sampling(self):
        scene = np.array(["a", "a", "a", "b", "c", "d", "a"])
        valid = np.array([False, True, True, True, True, False, False])
        keep = representatives(scene, valid, 12)
        self.assertTrue(valid[keep].all())
        np.testing.assert_array_equal(scene[keep], ["a", "b", "c"])
        np.testing.assert_array_equal(keep, representatives(scene, valid, 12))


if __name__ == "__main__":
    unittest.main()
