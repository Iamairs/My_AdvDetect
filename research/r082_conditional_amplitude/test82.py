"""Causality, metric ties and computation checks, independent of evaluation data."""
import unittest

from model82 import (np, A, indices, calibrate, triangular_weights, blocks)
from pixel82 import Pixel, C, scores, torch


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_cholesky(self):
        x = np.random.default_rng(101).normal(size=(53, 17))
        w = triangular_weights(x, 12, A["ridge"])
        for j in range(5, 17):
            c = x[:, :j]
            beta = np.linalg.solve(c.T @ c + A["ridge"]*np.eye(j), c.T @ x[:, j])
            np.testing.assert_allclose(x @ w[:, j-5], x[:, j]-c@beta, atol=1e-12)

    def test_strict_future(self):
        net = Pixel().eval()
        side = A["side"]
        n, dim = 9, side**2
        inputs = torch.randint(C["bins"], (n, side, side))
        other = inputs.clone()
        idx = [0, 1, side-1, side, 37, 284, 290, dim-2, dim-1]
        for j, i in enumerate(idx):
            other[j].view(-1)[i:] = (other[j].view(-1)[i:] + 11) % C["bins"]
        # Fixed conditioning vector: changing the future cannot alter earlier probabilities.
        z = torch.randn(n, 512)
        with torch.no_grad():
            a, b = (net.both(t, z).flatten(2) for t in [inputs, other])
            for j, i in enumerate(idx*2):
                torch.testing.assert_close(a[j, :, :i+1], b[j, :, :i+1], atol=1e-7, rtol=0.)
            self.assertGreater((a-b).abs().max().item(), 1e-5)
            a, b = net.both(inputs, z).chunk(2, 0)
            self.assertGreater((a-b).abs().max().item(), 1e-5)
            aa, bb = net.both(inputs, z*2).chunk(2, 0)
            torch.testing.assert_close(b, bb)
            self.assertFalse(torch.equal(a, aa))
            torch.testing.assert_close(net(inputs[:1], z[:1]), a[:1], atol=2e-6, rtol=1e-5)

    def test_log_score(self):
        m = torch.randn(6, C["bins"], 5, 6)
        x = torch.rand(3, 5, 6)
        y = (C["bins"] * x).long()
        out = scores(m, y, x)
        p = m.softmax(1).gather(1, torch.cat([y, y])[:, None]).squeeze(1)
        cond, null = p.chunk(2, 0)
        expected = (null.double().log() - cond.double().log()).mean((1, 2))
        torch.testing.assert_close(out[:, 0], expected, atol=3e-7, rtol=1e-5)
        for k in (0, 3):
            torch.testing.assert_close(out[:, k], out[:, k+1] - out[:, k+2])

    def test_pool(self):
        x = np.random.default_rng(82).random((5,1,128,128), dtype=np.float32)
        expected = np.stack([x[:, 0, a:a+4, b:b+4].mean((1, 2))
                             for a in range(16, 112, 4) for b in range(16, 112, 4)], 1)
        np.testing.assert_allclose(blocks(x), expected, atol=2e-7)
        np.testing.assert_array_equal(blocks(x)[:1], blocks(x[:1]))

    def test_cut_and_ties(self):
        self.assertEqual(calibrate(np.arange(409)), 389)
        self.assertEqual(indices(np.arange(818), .05), 777)
        values = np.r_[np.arange(99), [98,98]]
        self.assertEqual(indices(values, .01), 98)
        self.assertEqual(sum(values > indices(values,.01)), 0)


if __name__ == "__main__":
    unittest.main()
