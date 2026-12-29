"""CPU tests of the mathematical controls, independent of the detector scores."""
import unittest
import torch
from torch.nn import functional as F

from base071 import OP, centered, setup
from probes071 import (Compensator, Mixer, Invariant, rotation, rotated, polytope, mask_proj,
                       plans, proj_draws, predictor, swap_views, split_bands, reduce_a)


class Operators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        cls.x = torch.randint(0, 256, (4, 1, 128, 128)).float() / 255
        cls.p = plans("cpu")

    def test_projection(self):
        mask, x = mask_proj("cpu"), self.x
        a = F.pixel_unshuffle(x, 2)
        v, mid, width, target, sign = polytope(x, mask)
        for b in (mid, mid + 0.5 * width * mask * sign):
            torch.testing.assert_close(v, polytope(F.pixel_shuffle(b, 2), mask)[0], rtol=1e-5, atol=2e-5)
        for uniform in (True, False):
            views, loss = proj_draws(x, predictor("proj"), self.p["proj"], uniform)
            self.assertTrue(loss.isfinite().all())
            for y in views.unbind(1):
                q = F.pixel_unshuffle(y, 2)
                for i, j in [(0, 1), (2, 3), (0, 2), (1, 3)]:
                    torch.testing.assert_close(a[:, i]+a[:, j], q[:, i]+q[:, j], atol=4e-7, rtol=0)
                torch.testing.assert_close((a-q)*(~mask), torch.zeros_like(a), atol=1e-7, rtol=0)
                self.assertLess(float((y*255 - (y*255).round()).abs().max()), 0.0001)

    def test_swaps_and_interactions(self):
        x = self.x
        perm = self.p["swap"]
        self.assertTrue((perm.sort(1).values == torch.arange(128**2)).all())
        full, a, b = torch.split(swap_views(x, perm), [1]+[OP["swap"]["partitions"]]*2, dim=1)
        torch.testing.assert_close((a-x[:, None]) + (b-x[:, None]), (full-x[:, None]).expand_as(a))
        self.assertEqual(int((perm[0] != torch.arange(128**2)).sum()), 2*OP["swap"]["pairs"])
        m1, m2, m12 = self.p["interact"][0].chunk(3)
        self.assertEqual(float((m1*m2).sum()), 0)
        torch.testing.assert_close(m1+m2, m12)
        probe = torch.randn(10, 128)
        z = lambda x: centered(x.mean(-2).squeeze(-2) @ probe.T)
        f = [z(x[:, None]*m) for m in [m1, m2, m12]]
        torch.testing.assert_close(f[0]+f[1], f[2], rtol=1e-5, atol=1e-5)

    def test_cancel(self):
        x = self.x
        masks = self.p["cancel"][:1].expand(len(x), -1, -1, -1)
        a = reduce_a(x, masks)
        ab, _ = Compensator()(a, masks, torch.randn(len(x), 10))
        torch.testing.assert_close(F.avg_pool2d(ab, 2), F.avg_pool2d(x, 2))
        self.assertEqual(float(((x-a)*(ab-a)).abs().max().detach()), 0)
        self.assertGreater(float((ab-a).abs().sum().detach()), 0)

    def test_bands(self):
        x = self.x
        w = Mixer()(x)
        torch.testing.assert_close(w.mean((-1, -2)), torch.full((4,1), 0.5))
        coarse, delta = split_bands(x, w)
        torch.testing.assert_close(F.avg_pool2d(coarse, 4), F.avg_pool2d(x, 4))
        self.assertLess(float((x+delta).max().detach()), 1.000001)
        self.assertGreater(float((x+delta).min().detach()), -0.000001)
        torch.testing.assert_close(F.pixel_unshuffle(delta, 2).std(dim=1), torch.zeros_like(w[:,0].repeat_interleave(2, -2).repeat_interleave(2, -1)))

    def test_orthogonality(self):
        x = self.x
        y = Invariant()(x)
        random = rotated(x, self.p["invariant"])
        for v in [random, y]:
            d = F.pixel_unshuffle((v-x[:, None]).flatten(0,1), 2).reshape(len(x),3,4,64,64)
            torch.testing.assert_close(d.sum(2), torch.zeros_like(d[:,:,0]), atol=3e-7, rtol=0)
            squares = (d*d).sum(2)
            torch.testing.assert_close(squares, squares[:, :1].expand_as(squares), rtol=1e-5, atol=1e-7)
            self.assertLess(float((d*d.roll(1,1)).sum(2).abs().max().detach()), 1e-7)
        torch.testing.assert_close((y-x[:,None]).square().sum(-1).sum(-1),
                                   (random-x[:,None]).square().sum(-1).sum(-1))


if __name__ == "__main__":
    unittest.main()
