"""Checks independent of a GPU and research artifacts."""
import unittest

import numpy as np
import torch
from torch import nn

from blocks057 import K, C, GRID, B
from score057 import aggregate, chosen_tile, SPATIAL
from intervals057 import draw, expand, quantile, rates
from matched057 import cut_at_count
from readout056 import threshold, scan


class ReportTests(unittest.TestCase):
    def test_identical_budget_with_duplicate_bootstrap_scenes(self):
        v = np.array([1., 2., 2., 4.])
        w = np.array([[1,1,1,1],[3,2,2,2],[3,2,0,1]])
        count = np.array([1,3,0])
        cut, frac = cut_at_count(v,w,count)
        pos = (v > cut[:,None]) + (v == cut[:,None])*frac[:,None]
        np.testing.assert_allclose((w*pos).sum(1), count)
        np.testing.assert_allclose(frac, [0.,.25,0.])

    def test_cut(self):
        v = np.arange(811)
        self.assertEqual(threshold(v, .05), 771)
        self.assertEqual(scan(np.arange(818), .05), 777)
        self.assertEqual((np.ones(811) > threshold(np.ones(811), .05)).sum(), 0)

    def test_repeats_share_weights(self):
        rng = np.random.default_rng(56)
        keys = np.repeat(np.arange(30), 3)
        w = expand(draw(keys, rng), keys)
        np.testing.assert_array_equal(w[:,::3],w[:,2::3])
        np.testing.assert_array_equal(w[0], np.ones(len(keys)))
        np.testing.assert_array_equal(w.sum(1), np.full(len(w), len(keys)))

    def test_weighted_order_stats(self):
        rng = np.random.default_rng(456)
        v = rng.integers(1, 25, size=97)
        w = rng.integers(0, 4, size=(19, 97))
        for independent, rule in [(True,threshold),(False,scan)]:
            c = quantile(v, w, .05, independent)
            actual = rates(v, w, c)[0]
            for i,row in enumerate(w):
                expanded = np.repeat(v, row)
                self.assertEqual(c[i], rule(expanded, .05))
                self.assertEqual(actual[i], np.mean(expanded > c[i]))

    def test_score_averaging(self):
        z = np.array([[2.,6.,-3.], [3.,2.,4.]])
        values = np.arange(2*K).reshape(2,K)
        loc = np.array([0,K-1])
        raw = dict(initial=z, mid=np.array([[0.],[0.]]), deep=np.array([[0.],[2.]]), tile=loc)
        for key in SPATIAL:
            if key.endswith("error"):
                raw[key] = values
            else:
                raw["z_" + key] = z[:,None,:] + values[:,:,None]
        dummy = dict(mean=np.zeros(1),scale=np.ones(1),coef=np.zeros((1,1)),bias=np.ones(1))
        r = aggregate(raw, dummy)
        np.testing.assert_allclose(r["error"], values.mean(1))
        np.testing.assert_allclose(r["replace"], (values**2).mean(1))
        np.testing.assert_allclose(r["signed_replace"], [0, (2*K-1)**2])
        np.testing.assert_allclose(r["ridge"], [1,1])
        np.testing.assert_allclose(r["margin"], [-4,-1])

    def test_signed_selector(self):
        net = nn.Module()
        net.backbone = nn.Module()
        net.backbone.layer3 = net.backbone.layer4 = net.backbone.avgpool = nn.Identity()
        net.backbone.fc = nn.Linear(C*GRID*GRID, 2, bias=False)
        with torch.no_grad():
            w = net.backbone.fc.weight.zero_().view(2,C,GRID,GRID)
            w[0, :, :B, :B] = 1.0
            w[0, :, -B:, -B:] = -5.0
        net.requires_grad_(False)
        x = torch.zeros(2,C,GRID,GRID)
        x[:,0,0,0] = 1.
        tile, counts = chosen_tile(net, x, net.backbone.fc(x.flatten(1)))
        self.assertTrue(tile.eq(0).all())
        self.assertTrue(counts[:,0].eq(C*B*B).all())
        self.assertTrue(counts[:,-1].eq(0).all())


if __name__ == "__main__":
    unittest.main()
