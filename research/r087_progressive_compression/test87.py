"""Small deterministic unit tests independent of attack cohorts."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from common87 import Codec, DIMS, W, torch, np
from score87 import support, pca_path
from detect87 import chip
from holdout87 import remove


class CompressionTests(unittest.TestCase):
    def test_support_uses_best_other_class(self):
        z = np.array([[[2., 6., 1.], [3., 1., 5.]], [[7., 6., 5.], [8., 2., 9.]]])
        np.testing.assert_array_equal(support(z, np.array([1, 0])), [[4, -4], [1, -1]])

    def test_prefix_and_shuffled_mask(self):
        torch.manual_seed(11)
        codec = Codec().double()
        x = torch.randn(3, W, dtype=torch.double)
        order = torch.randperm(DIMS[-1])
        for perm in (None, order):
            out = codec(x, order=perm)
            emitted = []
            for d in DIMS:
                keep = torch.arange(d) if perm is None else order[:d]
                a = torch.zeros(len(x), DIMS[-1], dtype=x.dtype)
                a[:, keep] = codec.encoder(x)[:, keep]
                emitted.append(codec.decoder(a))
            torch.testing.assert_close(out, torch.stack(emitted, 1))
            torch.testing.assert_close(codec(x, full=True), out[:, -1:])

    def test_pca_and_commutation(self):
        rng = np.random.default_rng(8)
        u = np.eye(W)[:, rng.permutation(W)[:DIMS[-1]]]
        x = rng.normal(size=(9, W))
        out = pca_path(x, u)
        self.assertTrue((np.diff(np.sum((x[:, None]-out)**2, axis=2), axis=1) <= 0).all())
        d = x[:1]-x[1:].mean(0)
        np.testing.assert_allclose(pca_path(d, u), out[:1]-out[1:].mean(0), atol=1e-12)

    def test_class_contrasts_and_center_cancellation(self):
        rng = np.random.default_rng(11)
        w = rng.normal(size=(10, W))
        centered = w-w.mean(0)
        q = np.linalg.svd(centered.T, full_matrices=False)[0][:, :9]
        x = rng.normal(size=(9, W))
        np.testing.assert_allclose(remove(x, q) @ centered.T, 0., atol=2.e-12)
        shift = x - rng.normal(size=(1, W))
        np.testing.assert_allclose(shift[0]-shift[1:].mean(0), x[0]-x[1:].mean(0), atol=1e-12)

    def test_input_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "chip.npy"
            a = np.arange(128*128, dtype=np.uint8).reshape(128, 128)
            np.save(f, a)
            Image.fromarray(a).save(f.with_suffix(".png"))
            np.testing.assert_array_equal(chip(f), chip(f.with_suffix(".png")))
            self.assertEqual(chip(f).shape, (1, 1, 128, 128))
            for invalid in (a[:32], a.astype(float), np.full((128, 128), np.nan), np.stack([a, a])):
                np.save(f, invalid)
                with self.assertRaises(ValueError):
                    chip(f)


if __name__ == "__main__":
    unittest.main()
