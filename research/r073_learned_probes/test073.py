"""不依赖攻击数据的数学与单图一致性测试。"""

import unittest

import torch
from torch.nn import functional as F

import ops073 as o
from probes071 import mask_proj, polytope, rotated


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        o.base.setup(o.T["seed"])
        x = torch.rand(5, 1, 128, 128)
        x[0] = 0
        x[1] = 1
        x[2] = 0.25
        x[3, :, ::2, ::2] = 0
        x[3, :, 1::2, 1::2] = 1
        cls.x = x

    def test_rotation_trace(self):
        x = self.x
        p = F.pixel_unshuffle(x, 2)
        g = torch.randn_like(p)
        v = g - g.mean(1, True)
        cfg = o.base.OP["invariant"]
        s = torch.minimum(
            torch.minimum(p, 1 - p).amin(1, True),
            cfg["scale"] * p.std(1, correction=0, keepdim=True) + cfg["floor"],
        )
        trace = s.square() * v.square().sum(1, True)
        for _ in range(2):
            views = rotated(x, torch.randn_like(p))
            delta = F.pixel_unshuffle((views - x[:, None]).flatten(0, 1), 2).unflatten(0, (len(x), 3))
            energy = (delta * g[:, None]).sum(2).square().sum(1, True)
            torch.testing.assert_close(energy, trace, atol=1e-6, rtol=3e-5)

    def test_fixed_power(self):
        x = self.x
        p = F.pixel_unshuffle(x, 2)
        probes = o.Turn()
        chosen = probes(x)
        random = o.turn_pair(x, o.random_axis("cpu"))
        for y in (chosen, random, o.turn_pair(x, torch.zeros(1, 3, 64, 64))):
            d = F.pixel_unshuffle((y - x[:, None]).flatten(0, 1), 2).unflatten(0, (len(x), 2))
            torch.testing.assert_close(d.sum(2), torch.zeros_like(d[:, :, 0]), atol=6e-7, rtol=0)
            e = d.square().sum(2)
            torch.testing.assert_close(e[:, 0], e[:, 1], atol=6e-7, rtol=1e-5)
            torch.testing.assert_close(y.mean(1), 0.5 * (x + F.pixel_shuffle(p.mean(1, True).expand_as(p), 2)))
            self.assertTrue(y.min() >= 0 and y.max() <= 1)
            if y is chosen:
                reference = e
            else:
                torch.testing.assert_close(e, reference, atol=6e-7, rtol=1e-5)
        for i in range(3):
            torch.testing.assert_close(chosen[i], x[i].expand_as(chosen[i]))

    def test_reflection(self):
        x = self.x
        net = o.BlindCentre()
        with torch.no_grad():
            net.net.end[-1].weight.normal_(0, 0.06)
        p = F.pixel_unshuffle(x, 2)
        for parity in [0, 1]:
            mask = mask_proj("cpu", parity)
            y = o.mirror(x, net, parity)
            q = F.pixel_unshuffle(y, 2)
            self.assertTrue(y.min() >= 0 and y.max() <= 1)
            torch.testing.assert_close(o.mirror(y, net, parity), x, atol=4e-6, rtol=1e-4)
            torch.testing.assert_close(polytope(x, mask)[0], polytope(y, mask)[0], rtol=1e-4, atol=3e-5)
            for a, b in [(0, 1), (2, 3), (0, 2), (1, 3)]:
                torch.testing.assert_close(p[:, a] + p[:, b], q[:, a] + q[:, b], rtol=1e-5, atol=3e-7)
            torch.testing.assert_close(p * (~mask), q * (~mask), rtol=0, atol=0)

    def test_hidden(self):
        h = torch.randn(4, 512, 4, 4)
        mats = dict(
            axes=torch.linalg.qr(torch.randn(512, 512)).Q.T.contiguous(),
            mean=torch.randn(1, 512, 1, 1),
            scale=1 + torch.rand(1, 512, 1, 1),
        )
        net = o.FeatureCentre()
        with torch.no_grad():
            net.layers[-1].weight.normal_(0, 0.02)
        y = o.hidden(h, mats, net)
        visible = F.conv2d(y - h, mats["axes"][: o.C["hidden"]["keep"], :, None, None])
        torch.testing.assert_close(visible, torch.zeros_like(visible), atol=1.5e-5, rtol=0)
        torch.testing.assert_close(o.hidden(y, mats, net), h, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(o.hidden(h[:1], mats, net), y[:1], atol=1e-5, rtol=2e-5)

    def test_gradients_and_independence(self):
        turn = o.Turn()
        ctr = o.BlindCentre()
        for net, fun in [(turn, turn), (ctr, lambda v: o.mirror(v, ctr))]:
            result = fun(self.x)
            torch.testing.assert_close(fun(self.x[-1:]), result[-1:], atol=3e-5, rtol=1e-4)
            (result * torch.randn_like(result)).mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()
