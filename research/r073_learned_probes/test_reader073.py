"""用直接解线性方程复核 I 的联合读数，并核对 K 的分位映射。"""

import unittest

import torch

from conditional073 import coordinates, fit, fit_state, score
from rank073 import inverse, probabilities, quantile


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(73517)

    def normal(self, *sizes):
        return torch.randn(*sizes, dtype=torch.float64, generator=self.g)

    def test_joint_against_full_solve(self):
        # Include an imbalanced training set, different physical units and nonzero cross-covariance.
        y = torch.arange(10).repeat_interleave(torch.arange(5, 15))
        pred = torch.arange(27) % 10
        x = self.normal(len(y), 9) + self.normal(10, 9)[y]
        d = (x @ self.normal(9, 13) + self.normal(len(y), 13)) / 100
        z, v = self.normal(len(pred), 9), self.normal(len(pred), 13) / 100
        model = fit({"score": x}, {"sensor": d}, y)
        result = score({"score": z}, {"sensor": v}, pred, model)
        df = len(y) - 10

        def center(train, test):
            means = torch.stack([train[y == k].mean(0) for k in range(10)])
            ref = train - means[y]
            scale = torch.linalg.vector_norm(ref) / (df * train.shape[1]) ** 0.5
            return ref / scale, (test - means[pred]) / scale

        def solve(*blocks):
            train, test = [torch.cat(part, dim=1) for part in zip(*blocks)]
            cov = train.T @ train / df + torch.eye(train.shape[1], dtype=train.dtype) * 0.1
            return (torch.linalg.solve(cov, test.T).T * test).sum(1)

        a, b = center(x, z), center(d, v)
        joint, state, delta = solve(a, b), solve(a), solve(b)
        for name, expected in {
            "score_state": state,
            "sensor_score_joint": joint,
            "sensor_score_independent": state + delta,
            "sensor_score_change": delta,
            "sensor_score_residual": joint - state,
        }.items():
            torch.testing.assert_close(result[name], expected, rtol=1e-10, atol=1e-10)
        self.assertGreater((joint - state - delta).abs().max().item(), 0.1)

    def test_logits_have_no_common_component(self):
        x = self.normal(90, 14)
        x[:, 0] = 0
        y = torch.arange(len(x)) % 10
        z = self.normal(len(x), 10)
        state = fit_state(x, y)
        original = coordinates(x, z, state)
        shifted = coordinates(x, z + self.normal(len(x), 1), state)
        self.assertTrue(torch.isfinite(shifted["class"]).all())
        torch.testing.assert_close(original["score"], shifted["score"])
        torch.testing.assert_close(original["score"] @ state["score"].T, z - z.mean(1, keepdim=True))

    def test_uniform_quantile_edges(self):
        # A constant density has half as much probability in the two outer cells.
        z = torch.arange(129, dtype=torch.float64).reshape(1, 1, 1, -1) / 128
        mass = torch.ones(1, 33, 1, 129, dtype=torch.float64)
        mass[:, (0, -1)] = 0.5
        p, c = probabilities(mass.log())
        torch.testing.assert_close(quantile(z, p, c), z)
        torch.testing.assert_close(inverse(1 - z, p, c), 1 - z)

    def test_skewed_reflection(self):
        z = torch.rand(2, 1, 4, 17, dtype=torch.float64, generator=self.g)
        z[:, :, :, 0] = 0
        z[:, :, :, -1] = 1
        p, c = probabilities(4 * self.normal(2, 33, 4, 17))
        self.assertTrue((p > 0).all())
        torch.testing.assert_close(c[:, -1], torch.ones_like(c[:, -1]))
        forward = inverse(1 - quantile(z, p, c), p, c)
        reverse = inverse(1 - quantile(forward, p, c), p, c)
        torch.testing.assert_close(reverse, z, rtol=0, atol=5e-11)
        self.assertTrue((forward >= 0).all() and (forward <= 1).all())


if __name__ == "__main__":
    unittest.main()
