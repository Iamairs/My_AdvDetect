"""Statistics, dual-norm inference and image format checks, without experiment assets."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

from advdetect.detectors.baselines.dss import observe
from infer056 import JointDistanceMonitor, read_image, reference_input
from intervals056 import draw, expand, quantile, rates
from joint_capture056 import match_first_counts
from overlap056 import masks, orders
from readout056 import decision, scan, select_features, threshold


class CheckControls(unittest.TestCase):
    def test_repeat_only_affected_batch_at_tie(self):
        before = np.full((7, 2), 492.0)
        before[[3, 6], 0] = 493
        item = dict(holes=before, other=np.arange(7))
        ref = np.full(7, 492.0)

        def rerun(sl):
            n = len(ref[sl])
            return dict(holes=np.full((n, 2), 492), other=np.full(n, -1))

        logs = match_first_counts(item, ref, 3, rerun)
        self.assertEqual([entry["start"] for entry in logs], [3, 6])
        np.testing.assert_array_equal(item["other"], [0, 1, 2, -1, -1, -1, -1])
        self.assertEqual(match_first_counts(item, ref, 3, rerun), [])
        item["holes"][0, 0] = 494
        with self.assertRaisesRegex(ValueError, "unexpected"):
            match_first_counts(item, ref, 3, rerun)

    def test_reference_size_contains_no_other_image(self):
        from base056 import R

        x = torch.rand(1, 1, 32, 32)
        actual = reference_input(x, "reference")
        self.assertEqual(len(actual), R["batch"])
        torch.testing.assert_close(actual, x.expand_as(actual))
        self.assertIs(x, reference_input(x, "native"))
        with self.assertRaises(ValueError):
            reference_input(actual, "reference")

    def test_permuted_masks_keep_counts_including_ties(self):
        order = orders(5, 64)
        h = np.array([[7, 6], [7, 7], [7, 8], [8, 7], [7, 7]])
        c = np.array([[7, 13], [7, 7], [7, 8], [8, 9], [7, 11]])
        m = masks(order, (1, 8, 8), h, c)
        np.testing.assert_array_equal((1 - m).sum((2, 3, 4)).T, h)
        np.testing.assert_array_equal((1 - m.cumprod(0)).sum((2, 3, 4)).T, c)
        self.assertEqual(set(np.unique(m)), {0, 1})
        np.testing.assert_array_equal(m[:, ::-1], masks(order[::-1], (1, 8, 8), h[::-1], c[::-1]))
        c[-1, 1] = 15
        with self.assertRaisesRegex(ValueError, "bad overlap"):
            masks(order, (1, 8, 8), h, c)

    def test_weighted_intervals_equal_explicit_resamples(self):
        rng = np.random.default_rng(5601)
        v = rng.integers(10, size=180)
        scenes = np.repeat(np.arange(60), 3)
        sim = expand(draw(rng, scenes), scenes)[:30]
        raw = [np.repeat(v, w) for w in sim]
        cal, same = [quantile(v, sim, 0.05, independent) for independent in (True, False)]
        np.testing.assert_array_equal(cal, [threshold(s, 0.05) for s in raw])
        np.testing.assert_array_equal(same, [scan(s, 0.05) for s in raw])
        values = rng.integers(10, size=len(v))
        for z, reference in zip(rates(values, sim, cal, same), [cal, same], strict=True):
            ref = [
                np.mean(np.repeat(values, w) > cut) for w, cut in zip(sim, reference, strict=True)
            ]
            np.testing.assert_allclose(z, ref)
        np.testing.assert_array_equal(sim[:, 0], sim[:, 1])

    def test_joint_feature_order(self):
        x = np.arange(1200).reshape(10, 10, 2, 2, 3)
        a = dict(features=x)
        chosen = select_features(a, norm="l1_l2", steps=2)
        np.testing.assert_array_equal(
            chosen, np.c_[x[:, :2, ..., 1].reshape(10, 8), x[:, :2, ..., 0].reshape(10, 8)]
        )
        with self.assertRaises(ValueError):
            select_features(a, variant="raw_logits", norm="l1_l2")

    def test_torch_readout_vs_offline_scores(self):
        class Inpaint(nn.Module):
            def forward(self, x, mask):
                return x * mask + (1 - mask) * 0.45

        rng = np.random.default_rng(551)
        torch.manual_seed(558)
        net = nn.Sequential(nn.Flatten(), nn.Linear(25, 5)).eval()
        repair = Inpaint().eval()
        images = torch.rand(8, 1, 5, 5)
        head = dict(
            mean=rng.normal(size=80),
            scale=rng.uniform(0.6, 2, size=80),
            coefficient=rng.normal(size=80),
            intercept=0.01,
        )
        settings = dict(loops=10, rate=0.03, parameters=head)
        monitor = JointDistanceMonitor(net, repair, settings).eval()
        x = observe(net, repair, images, loops=10, rate=0.03)
        v = select_features({"features": x["features"].numpy()}, norm="l1_l2")
        np.testing.assert_allclose(monitor.decision(images).numpy(), decision(v, head), atol=1e-9)
        self.assertTrue(
            torch.allclose(monitor.score(images), torch.sigmoid(monitor.decision(images)))
        )
        with self.assertRaisesRegex(ValueError, "offline"):
            monitor.decision(images.requires_grad_())

    def test_png_scaling_and_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "input.png"
            a = np.arange(128 * 128, dtype=np.int32).reshape(128, 128).astype(np.uint8)
            Image.fromarray(a).save(f)
            x = read_image(f)
            self.assertEqual(tuple(x.shape), (1, 1, 128, 128))
            self.assertEqual(float(x.min()), 0)
            self.assertEqual(float(x.max()), 1)
            np.testing.assert_allclose(x[0, 0].numpy(), a / 255)
            Image.fromarray(a).convert("RGB").save(f)
            with self.assertRaisesRegex(ValueError, "linear-amplitude"):
                read_image(f)
            Image.fromarray(a[:64]).save(f)
            with self.assertRaises(ValueError):
                read_image(f)


if __name__ == "__main__":
    unittest.main()
