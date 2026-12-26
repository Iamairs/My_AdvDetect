"""Small independent CPU tests for the DSS equations, no MSTAR files required."""

import math
import unittest
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from advdetect.detectors.baselines.dss_repair import (
    Partial,
    Repair,
    mask_from_gradient,
    input_gradient,
    combine,
)
from advdetect.detectors.baselines.dss import DSSMonitor, observe


class OffsetRepair(nn.Module):
    def forward(self, x, m):
        return x * 0.72 + 0.09 + 0.22 * (1 - m)


class DSSEquations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5612)
        self.net = (
            nn.Sequential(nn.Flatten(), nn.Linear(25, 7), nn.Tanh(), nn.Linear(7, 4))
            .eval()
            .double()
        )
        self.repair = OffsetRepair().eval().double()
        self.x = torch.rand(5, 1, 5, 5, dtype=torch.double)

    def test_signed_mask_ties_and_ratio(self):
        g = torch.tensor([[-1.0, -2.0, 6.0, -2.0, 0.0], [8.0, -6.0, -7.0, -4.0, -2.0]]).view(
            2, 1, 1, 5
        )
        mask = mask_from_gradient(g, 0.2).flatten(1)
        torch.testing.assert_close(
            mask, torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0, 1.0]])
        )
        x = torch.arange(16384.0).reshape(1, 1, 128, 128)
        self.assertEqual(int((1 - mask_from_gradient(x, 0.03)).sum()), 492)

    def test_cross_entropy_gradient(self):
        inp = self.x.clone().requires_grad_()
        out = self.net(inp)
        expected = torch.autograd.grad(F.cross_entropy(out, out.argmax(1), reduction="sum"), inp)[0]
        z, grad = input_gradient(self.net, self.x)
        torch.testing.assert_close(z, out.detach())
        torch.testing.assert_close(grad, expected)
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))

    def test_ce_at_high_confidence(self):
        net = nn.Sequential(nn.Flatten(), nn.Linear(1, 2, bias=False)).eval()
        with torch.no_grad():
            net[1].weight.copy_(torch.tensor([[50.0], [1.0]]))
        _, g = input_gradient(net, torch.ones(1, 1, 1, 1))
        expected = -49 / (1 + math.exp(49))
        self.assertAlmostEqual(float(g) / expected, 1, places=5)

    def test_partial_convolution_with_missing_neighbors(self):
        layer = Partial(1, 1, 3, kind="last").eval()
        with torch.no_grad():
            layer.conv.weight.fill_(1)
            layer.conv.bias.fill_(2)
        x = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]])
        mask = torch.zeros_like(x)
        mask[0, 0, 0, 0] = 1
        y, v = layer((x, mask))
        torch.testing.assert_close(
            v, torch.tensor([[[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]])
        )
        torch.testing.assert_close(y, 11 * v)
        y2, _ = layer((x + (1 - mask) * 800, mask))
        torch.testing.assert_close(y, y2)

    def test_partial_counts_on_skip(self):
        layer = Partial(3, 1, 1, kind="last").eval()
        with torch.no_grad():
            layer.conv.weight.fill_(1)
            layer.conv.bias.zero_()
        a = torch.tensor([[[[7.0, 2.0]], [[3.0, 1.0]]]])
        b = torch.tensor([[[[4.0, 8.0]]]])
        y, v = layer((a, torch.tensor([[[[1.0, 0.0]]]])), (b, torch.tensor([[[[0.0, 1.0]]]])))
        torch.testing.assert_close(y, torch.tensor([[[[15.0, 24.0]]]]))
        self.assertEqual(int(v.sum()), 2)

    def test_inpainting_cannot_read_holes(self):
        model = Repair(dict(channels=[4, 8], input_mean=0.2, input_std=0.3)).eval().double()
        m = (torch.rand_like(self.x) > 0.4).double()
        a = model(self.x, m)
        b = model(self.x * m, m)
        torch.testing.assert_close(a, b)
        merged = combine(self.x, b, m)
        torch.testing.assert_close(merged[m == 1], self.x[m == 1])
        torch.testing.assert_close(merged[m == 0], b[m == 0])

    def test_all_features_against_explicit_per_image_recurrence(self):
        with torch.inference_mode():
            obs = observe(self.net, self.repair, self.x.clone(), loops=4, rate=0.2)
        for i, row in enumerate(self.x):
            start = row[None]
            z0 = self.net(start).detach()
            curr = start.clone()
            for j in range(4):
                curr = curr.detach().requires_grad_()
                before = self.net(curr)
                g = torch.autograd.grad(F.cross_entropy(before, before.argmax(1)), curr)[0]
                m = (g > g.flatten().sort().values[4]).double()
                whole = self.repair(curr * m, m).clip(0, 1).detach()
                curr = torch.where(m.bool(), curr.detach(), whole)
                for k, v in enumerate((curr, whole)):
                    z = self.net(v).detach()
                    torch.testing.assert_close(obs["logits"][i, j, k], z[0])
                    for axis, diff in enumerate([v - start, z - z0]):
                        ref = [np.linalg.norm(diff.numpy().ravel(), ord=p) for p in [2, 1, np.inf]]
                        np.testing.assert_allclose(
                            obs["features"][i, j, axis, k].numpy(), ref, atol=1e-12
                        )

    def test_fixed_mask_is_idempotent(self):
        a = observe(self.net, self.repair, self.x, loops=3, rate=0.2, mask_rule="fixed")
        b = observe(self.net, self.repair, self.x, loops=1, rate=0.2)
        for key in ("features", "logits", "holes", "coverage"):
            torch.testing.assert_close(a[key], b[key].expand_as(a[key]))

    def test_monitor_and_guards(self):
        c = np.arange(8) / 10
        m = DSSMonitor(
            self.net,
            self.repair,
            loops=2,
            rate=0.2,
            norm="l2",
            coefficient=c,
            mean=np.ones(8) * 0.4,
            scale=np.ones(8) * 0.3,
            intercept=-0.2,
        ).eval()
        v = (
            observe(self.net, self.repair, self.x, loops=2, rate=0.2)["features"][..., 0]
            .flatten(1)
            .numpy()
        )
        expected = 1 / (1 + np.exp(-((v - 0.4) / 0.3 @ c - 0.2)))
        np.testing.assert_allclose(m.score(self.x).numpy(), expected)
        with self.assertRaises(ValueError):
            m.score(self.x - 2)
        with self.assertRaises(ValueError):
            m.score(self.x.clone().requires_grad_())
        with self.assertRaises(ValueError):
            m.train().score(self.x)


if __name__ == "__main__":
    unittest.main()
