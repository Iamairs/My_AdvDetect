"""Projection invariants and a one-image replay. Run with unittest from this directory."""
import unittest

from common83 import np, torch, normal_sets, standardized, indices
from paths83 import project, score, tensors
from calibrate83 import frozen


class Geometry(unittest.TestCase):
    def test_projection_and_orthogonality(self):
        rng = np.random.default_rng(718)
        q = torch.from_numpy(np.linalg.qr(rng.normal(size=(60, 4)))[0])
        v = torch.from_numpy(rng.normal(size=(17, 60)))
        lower = torch.full_like(v, -10.)
        d, _ = project(v, lower, q)
        torch.testing.assert_close(d, v - (v @ q) @ q.T, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(d @ q, torch.zeros((17, 4), dtype=d.dtype), atol=1e-12, rtol=0.)

    def test_nonnegative_active_set(self):
        # Project onto y0 + y1 + y2 = 1, all entries >= 0. Unique closest point is [0,.7,.3].
        h = torch.tensor([[.2, .5, .3]], dtype=torch.float64)
        q = torch.ones((3, 1), dtype=torch.float64) / 3**.5
        v = torch.tensor([[-.9, .3, .1]], dtype=h.dtype)
        d, _ = project(v, -h, q)
        torch.testing.assert_close(h + d, torch.tensor([[0., .7, .3]], dtype=h.dtype))

    def test_empirical_cut_with_ties(self):
        a = np.r_[np.arange(18), 19., 19.]
        self.assertEqual(indices(a, .05), 19.)
        self.assertEqual(int((a > indices(a, .05)).sum()), 0)


class FrozenModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.par, cls.cuts = frozen()
        data, _, _ = normal_sets()
        cls.rows = {k: v[:5] for k, v in data["dev"].items()}

    def test_score_uses_only_features(self):
        a, _ = score(self.net, self.par, self.rows)
        fields = {k: self.rows[k] for k in ("deep", "signed", "c3")}
        b, _ = score(self.net, self.par, fields, batch=1)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1e-10, rtol=1e-10)
        e = a["errors"]
        np.testing.assert_allclose((e[:, 1, 1:] - e[:, 0, 1:]).mean(1), a["values"][:, 0])

    def test_centered_scores_from_original_head(self):
        x = self.rows["deep"].astype(float)
        t = tensors(self.par)
        y, obs = standardized(self.rows, self.par)
        y = torch.from_numpy(y).requires_grad_(True)
        loss = 0.5 * (self.net(y) - torch.from_numpy(obs)).square().sum()
        grad = torch.autograd.grad(loss, y)[0]
        disp, _ = project(-t["step"] * grad, torch.from_numpy(-x) / t["deep_sd"], t["decision"])
        move = disp.numpy() * self.par["deep_sd"]
        new = x + move
        self.assertGreaterEqual(new.min(), -1.e-12)
        self.assertGreater(np.linalg.norm(move), 1e-3)
        z, z2 = [a @ self.par["weight"].T + self.par["bias"] for a in (x, new)]
        np.testing.assert_allclose(z[:, :, None] - z[:, None, :],
                                   z2[:, :, None] - z2[:, None, :], atol=1e-10, rtol=0)
        self.assertEqual(t["decision"].shape, (512, 9))

    def test_gradient_direction(self):
        y, obs = standardized(self.rows, self.par)
        h = torch.from_numpy(y).requires_grad_(True)
        t = torch.from_numpy(obs)
        u = torch.from_numpy(np.random.default_rng(11).normal(size=h.shape))
        loss = lambda z: 0.5 * (self.net(z) - t).square().sum()
        finite = (loss(h + 1e-6 * u) - loss(h - 1e-6 * u)) / 2e-6
        torch.testing.assert_close(finite, (torch.autograd.grad(loss(h), h)[0] * u).sum(),
                                   atol=1e-7, rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
