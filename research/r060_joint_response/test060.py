"""Synthetic checks. No images, classifier or detector checkpoint required."""
import unittest

import numpy as np
import torch
from scipy.stats import multivariate_normal

from likelihood060 import L, R, pair_nll, pairs, ridge_fit, ridge_predict
from model060 import (
    K, M, ResponseHead, contrast_basis, fixed, joint_loss, random_masks, shuffled, up, views,
)


class TestPrecheck(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(600)
        self.gen = np.random.default_rng(60)

    def test_pattern(self):
        m = torch.cat([fixed(), random_masks(100, self.gen), shuffled(fixed())])
        self.assertTrue((m.sum((-1, -2)) == M["group"]).all())
        self.assertFalse((m[:, 0] & m[:, 1]).any())
        u = m.any(dim=1)
        self.assertFalse((u[:, 1:, :] & u[:, :-1, :]).any())
        self.assertFalse((u[:, :, 1:] & u[:, :, :-1]).any())
        self.assertTrue(torch.equal(u[0], u[-1]))
        self.assertEqual((m[0] != m[-1]).sum(), 16)

    def test_no_leakage(self):
        m = fixed(3)
        x = torch.randint(0, 256, (3, 1, 128, 128)).float() / 256
        c, xa, xb = views(x, m)
        a, b = up(m, 128).chunk(2, dim=1)
        self.assertTrue(torch.equal(xa, torch.where(a, x, c)))
        self.assertTrue(torch.equal(xb, torch.where(b, x, c)))
        self.assertTrue(torch.equal(x, torch.where(a, xa, xb)))
        swap = x.reshape(3, 1, 64, 2, 64, 2).flip(-1).reshape_as(x)
        other = torch.where(a, swap, x)
        c1, xa1, xb1 = views(other, m)
        self.assertTrue(torch.equal(c, c1))
        self.assertTrue(torch.equal(xb, xb1))
        self.assertFalse(torch.equal(xa, xa1))

    def test_equivariance(self):
        head = ResponseHead(torch.randn(K, 512)).eval()
        x, m = torch.randn(3, 128, 16, 16), fixed(3)
        mu, cov = head(x, m)
        m2, c2 = head(x, m.flip(1))
        idx = torch.arange(2*K).roll(K)
        torch.testing.assert_close(mu.flip(1), m2)
        torch.testing.assert_close(cov[:, idx][:, :, idx], c2)
        self.assertGreater(torch.linalg.eigvalsh(cov).min().item(), 0)
        y = torch.randn_like(mu)
        loss = joint_loss(y, mu, cov, contrast_basis().float())
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_contrasts(self):
        q = contrast_basis()
        torch.testing.assert_close(q @ q.T, torch.eye(2*K-2, dtype=q.dtype))
        mu = torch.randn(3, 2, K, dtype=q.dtype)
        y = torch.randn_like(mu)
        a = torch.randn(3, 2*K, 3, dtype=q.dtype)
        cov = a @ a.mT + torch.eye(2*K, dtype=q.dtype)
        main = joint_loss(y, mu, cov, q)
        torch.testing.assert_close(main, joint_loss(y + torch.randn(3, 2, 1), mu, cov, q))
        expected = torch.distributions.MultivariateNormal(mu.flatten(1) @ q.T,
                                                         covariance_matrix=q @ cov @ q.T)
        torch.testing.assert_close(main, -expected.log_prob(y.flatten(1) @ q.T).mean()/len(q))
        nll = pair_nll(pairs(y.numpy(), mu.numpy(), cov.numpy()))
        for i, j in enumerate([0, 14, 44]):
            v = np.zeros((2, 2*K))
            v[0, L[j]], v[0, R[j]] = 1, -1
            v[1, K:] = v[0, :K]
            delta = v @ (y[i] - mu[i]).flatten().numpy()
            ref = multivariate_normal.logpdf(delta, cov=v @ cov[i].numpy() @ v.T)
            self.assertAlmostEqual(nll[i, j], -ref, places=10)

    def test_linear_equivariance(self):
        x = self.gen.normal(size=(40, 2, 7))
        y = self.gen.normal(size=(40, 2, K))
        r = ridge_fit(x, y)
        a = ridge_predict(x, r)
        np.testing.assert_allclose(a[:, ::-1], ridge_predict(x[:, ::-1], r))
        np.testing.assert_allclose(a.mean(-1), 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
