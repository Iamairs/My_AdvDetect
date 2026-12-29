"""独立算式核验及补充网络的几何约束。"""

import unittest

import torch
from torch.nn import functional as F

from ops073 import base as b, T, C
from contrast073 import mismatch
from score073 import fit_moments, calibrated
from pairs073 import masks
from orient073 import pair, nearest
from ordinary073 import moments, project
from orthogonal073 import Axis, prepare, reflect


class Additional(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.setup(T["seed"])

    def test_cyclic(self):
        ids = torch.tensor([1, 1, 1, 5, 1, 2, 1])
        torch.testing.assert_close(mismatch(ids), torch.tensor([3, 3, 3, 4, 5, 6, 3]))
        self.assertTrue(torch.all(ids != ids[mismatch(ids)]))

    def test_halves(self):
        x, y = torch.rand(2, 4, 1, 128, 128)
        a = masks("cpu")[None]
        first = torch.where(a, x[:, None], y[:, None])
        last = torch.where(a, y[:, None], x[:, None])
        torch.testing.assert_close(first + last, (x + y)[:, None].expand_as(first))
        v = F.pixel_unshuffle(a.flatten(0, 1).float(), 2)
        torch.testing.assert_close(v, v[:, :1].expand_as(v))

    def test_orthogonal(self):
        x = torch.rand(6, 1, 128, 128)
        x[0] = 0
        x[1] = 1
        x[2:] = x[2:] * 0.20 + 0.4
        model = Axis()
        with torch.no_grad():
            model.net.end[-1].weight.normal_(0, 0.1)
        for parity in (0, 1):
            cells = prepare(x, parity)
            y = reflect(cells, model(cells))
            self.assertTrue(y.min() >= 0 and y.max() <= 1)
            self.assertFalse(torch.equal(y, x))
            torch.testing.assert_close(x[:2], y[:2], atol=0, rtol=0)
            q = prepare(y, parity)
            torch.testing.assert_close(q["context"], cells["context"], atol=3e-5, rtol=3e-5)
            torch.testing.assert_close(x, reflect(q, model(q)), atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(F.avg_pool2d(x.square(), 4), F.avg_pool2d(y.square(), 4))
            for pool in ((1, 2), (2, 1)):
                torch.testing.assert_close(F.avg_pool2d(x, pool), F.avg_pool2d(y, pool))
            (x - y).square().mean().backward()
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_reverse(self):
        x, y = torch.randn(2, 18, 9, dtype=torch.double)
        A = torch.randn(9, 9, dtype=torch.double)
        md = dict(mean=x.mean(0), std=x.std(0), centers=x[:4], inv=A.T @ A)
        cov = torch.eye(9, dtype=x.dtype)
        f = pair(x, y, md, cov)
        rev = pair(y, x, md, cov)
        for k in f:
            torch.testing.assert_close(f[k], -rev[k])

        def squared(q):
            diff = (q - md["mean"]) / md["std"]
            z = diff[:, None] - md["centers"][None]
            return torch.einsum("bki,ij,bkj->bk", z, md["inv"], z)

        j = squared((x + y) / 2).argmin(1)
        expected = (squared(x) - squared(y))[torch.arange(len(x)), j] / 2
        torch.testing.assert_close(f["drop"], expected)
        torch.testing.assert_close(nearest(x, md)[0], squared(x).min(1).values)

    def test_whitening(self):
        data = torch.randn(40, 3, 8, dtype=torch.double)
        stats = fit_moments(data)
        features = data.flatten(0, 1)
        cov = torch.cov(features.T)
        cov.diagonal().add_(C["ridge"] * cov.diagonal().mean())
        z = features - features.mean(0)
        scores = (torch.linalg.solve(cov, z.T).T * z).sum(1).view(len(data), -1).mean(1)
        torch.testing.assert_close(scores, calibrated(data, stats))

    def test_project(self):
        a, c = torch.randn(2, 60, 13, dtype=torch.double)
        info = moments(a, c + 1)
        x = (
            info["mu"][None]
            + torch.tensor([-1.0, 0.0, 0.5, 1.0, 4.0], dtype=a.dtype)[:, None] * info["direction"]
        )
        result = project(x, info)
        torch.testing.assert_close(result["coefficient"], torch.tensor([0.0, 0.0, 0.5, 1.0, 4.0], dtype=a.dtype))
        torch.testing.assert_close(result["profile"][1:], torch.zeros(4, dtype=a.dtype))
        self.assertTrue(result["profile"][0] > 0)
        torch.testing.assert_close(result["profile"][0], result["pooled"][0])


if __name__ == "__main__":
    unittest.main()
