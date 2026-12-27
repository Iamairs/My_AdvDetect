"""Synthetic checks for the information boundary, masks, and localized interventions."""
import unittest

import torch
import numpy as np
from torch import nn

from base057 import M
from blocks057 import B, C, GRID, K, Predictor, layout, pick, tokens, substitute, views


class Mini(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.conv1 = nn.AvgPool2d(8)
        self.backbone.bn1 = nn.Identity()
        self.backbone.relu = nn.Identity()
        self.backbone.maxpool = nn.Identity()
        self.backbone.layer1 = nn.Identity()
        self.backbone.layer2 = nn.Conv2d(1, C, 3, padding=1)

    def normalize(self, x):
        return x


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(372)
        cls.hidden, cls.visible, cls.pixels = layout()
        cls.model = Mini().eval().requires_grad_(False)
        cls.predictor = Predictor(torch.zeros(GRID**2, C), torch.ones(C)).eval()

    def test_partition(self):
        self.assertTrue(self.pixels.sum(0).eq(1).all().item())
        self.assertTrue(self.pixels.flatten(1).sum(1).eq(M["block"]**2).all().item())
        np.testing.assert_array_equal(self.hidden.flatten().sort().values, np.arange(GRID**2))
        for h, v in zip(self.hidden, self.visible):
            self.assertFalse(set(h.tolist()) & set(v.tolist()))
            self.assertEqual(len(v)+len(h), GRID**2)

    def test_substitution(self):
        x = torch.randn(K, C, GRID, GRID)
        y = torch.randn(K, B**2, C)
        z = substitute(x, self.hidden, y)
        self.assertTrue(torch.equal(pick(tokens(z), self.hidden), y))
        self.assertTrue(torch.equal(pick(tokens(z), self.visible), pick(tokens(x), self.visible)))
        self.assertTrue(torch.equal(x, substitute(x, self.hidden, pick(tokens(x), self.hidden))))

    def test_target_invisible(self):
        # Without input-side masking an adjacent token would see the edited pixels.
        x = torch.rand(1, 1, M["image"], M["image"])
        pair = torch.cat((x, x.masked_fill(self.pixels[5], 1.0)))
        _, tile, _, ctx, _ = next(views(self.model, pair, K*2))
        self.assertTrue(torch.equal(ctx[5], ctx[K+5]))
        self.assertFalse(torch.equal(ctx[0], ctx[K]))
        with torch.no_grad():
            z = self.predictor(ctx, tile)
            torch.testing.assert_close(z[5], z[K+5])

    def test_chunking_and_order(self):
        images = torch.rand(3, 1, M["image"], M["image"])
        parts = list(views(self.model, images, 7))
        all_views = next(views(self.model, images, 3*K))
        for field, y in enumerate(all_views):
            torch.testing.assert_close(torch.cat([x[field] for x in parts]), y)
        np.testing.assert_array_equal(all_views[0]*K+all_views[1], np.arange(3*K))

    def test_other_samples_do_not_enter_prediction(self):
        v = torch.randn(4, GRID**2 - B**2, C)
        loc = torch.arange(4)
        with torch.no_grad():
            y = self.predictor(v, loc)
            v[1:] *= 10
            torch.testing.assert_close(self.predictor(v, loc)[0], y[0])

    def test_prediction_uses_visible_tokens(self):
        ctx = torch.randn(3, GRID**2 - B**2, C, requires_grad=True)
        p = self.predictor(ctx, torch.arange(3))
        self.assertEqual(p.shape, (3, B**2, C))
        grad = torch.autograd.grad(p.square().mean(), ctx)[0]
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
