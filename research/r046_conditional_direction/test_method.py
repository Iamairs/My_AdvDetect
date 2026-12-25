"""Analytical checks independent of MSTAR and of the experiment's CUDA device."""

import unittest
from pathlib import Path
import sys
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import noise_block
from directions import dot, direction, random_phase, unit, same_pair
from scoring import batch_scores, directional_variance, normalize_projection, one_draw


class LinearDenoiser(nn.Module):
    sigma = 0.2

    def forward(self, y):
        return 0.5 + (y - 0.5) * 0.6


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(461)
        torch.set_num_threads(2)

    def test_matrix_and_finite_difference(self):
        y = torch.randn(8, 5, dtype=torch.float64).requires_grad_(True)
        matrix = torch.randn(5, 5, dtype=torch.float64)
        u, _ = unit(torch.randn_like(y))
        f = lambda t: torch.tanh(t @ matrix.T)
        direct = dot((1 - f(y).square()) * (u @ matrix.T), u)
        auto = directional_variance(f(y), y, u)
        fd = dot((f(y + 1e-5*u) - f(y - 1e-5*u)) / 2e-5, u)
        torch.testing.assert_close(auto, direct, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(auto, fd, atol=1e-8, rtol=1e-8)

    def test_gaussian_conditional_mean(self):
        # Exact Gaussian posterior with heteroscedastic components. Direction depends on y.
        scale = torch.tensor([0.25, 0.5, 2., 3.])
        x = torch.randn(60000, 4) * scale
        y = (x + torch.randn_like(x)).requires_grad_(True)
        d = y * (scale.square() / (1 + scale.square()))
        u, size = unit(d.detach().sin())
        slope = directional_variance(d, y, u)
        _, score = normalize_projection(x - d.detach(), u, size, slope, 1)
        self.assertLess(abs(score.mean().item() - 1), .025)
        for ix in slope.argsort().chunk(4):
            self.assertLess(abs(score[ix].mean().item() - 1), .045)

    def test_scores_use_pair_on_estimate(self):
        x = torch.zeros(2, 1, 2, 2).double()
        noise = torch.full_like(x, 5)
        net = nn.Sequential(nn.Flatten(), nn.Linear(4, 3, dtype=torch.float64))
        net[1].weight.data.copy_(torch.tensor([[0.] * 4, [1.,0,0,0], [0.,1.,0,0]]))
        net[1].bias.data.copy_(torch.tensor([.5, .1, 0]))
        model = LinearDenoiser()
        scores = batch_scores(net, model, x, noise[None], torch.Generator())
        self.assertTrue((scores["pred"] == 0).all())
        self.assertTrue((scores["den_pred"] == 1).all() and (scores["den_runner_up"] == 2).all())
        self.assertTrue((scores["slope"] - .6).abs().max() < 1e-12)
        self.assertTrue((scores["standard"] == 0).all())
        self.assertFalse(any(p.grad is not None for p in net.parameters()))

    def test_identical_score_with_and_without_controls(self):
        x = torch.rand(4, 1, 8, 8)
        noise = torch.randn_like(x)
        net = nn.Sequential(nn.Flatten(), nn.Linear(64, 5)).eval()
        den = LinearDenoiser()
        z = net(x)
        single = one_draw(net, den, x, noise, z, controls=False)
        with_null = one_draw(net, den, x, noise, z, torch.Generator(), net)
        torch.testing.assert_close(with_null["standard"], single)
        torch.testing.assert_close(with_null["other_standard"], single)
        torch.testing.assert_close(with_null["phase_slope"], torch.full_like(single, .6))

    def test_phase_control_and_zero_gradient(self):
        field = torch.randn(10, 1, 16, 16, dtype=torch.float64)
        u, _ = unit(field)
        v = random_phase(u, torch.Generator())
        torch.testing.assert_close(torch.fft.fft2(u).abs(), torch.fft.fft2(v).abs())
        torch.testing.assert_close(dot(v, v), torch.ones(len(v), dtype=v.dtype))
        net = nn.Sequential(nn.Flatten(), nn.Linear(256, 3)).double()
        nn.init.zeros_(net[1].weight)
        u, length, pair, _ = direction(net, field)
        self.assertTrue(same_pair(pair, pair.flip(1)).all())
        _, value = normalize_projection(field, u, length, -torch.ones_like(length), .1)
        self.assertTrue((value == 0).all())

    def test_draws_are_paired_but_seeds_independent(self):
        import capture
        from unittest.mock import patch
        with patch.object(capture, "DEV", "cpu"):
            a = noise_block([1, 3, 5], (1, 8, 8), 4, 500)
            b = noise_block([5, 1], (1, 8, 8), 4, 500)
            c = noise_block([1, 3, 5], (1, 8, 8), 4, 501)
        torch.testing.assert_close(a[:, [2, 0]], b)
        self.assertFalse(torch.equal(a, c))
        self.assertFalse(torch.equal(a[0], a[1]))


if __name__ == "__main__":
    unittest.main()
