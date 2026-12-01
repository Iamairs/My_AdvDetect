from __future__ import annotations

import sys
from pathlib import Path
import unittest

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies" / "sar_layer_fusion"))
from run_probe_response import ResponseRegressor, gaussian_blur, probe_images, response_rms
from evaluate_probe_response_attacks import differentiable_score
from advdetect.models.backbones import build_classifier


class ProbeResponseTests(unittest.TestCase):
    def test_gaussian_blur_preserves_constant_image(self):
        image = torch.full((2, 1, 32, 32), 0.37)
        blurred = gaussian_blur(image, sigma=0.8)
        torch.testing.assert_close(blurred, image, atol=1e-6, rtol=0)

    def test_probe_is_convex_and_keeps_input_range(self):
        images = torch.rand(3, 1, 32, 32)
        view, sigma = probe_images(images, {"sigma_fraction": 0.03, "blend": 0.05})
        self.assertGreater(sigma, 0)
        self.assertGreaterEqual(float(view.min()), 0.0)
        self.assertLessEqual(float(view.max()), 1.0)
        self.assertLessEqual(float((view - images).abs().max()), 0.05 + 1e-6)

    def test_response_rms_does_not_cancel_opposite_spatial_changes(self):
        delta = torch.zeros(1, 2, 4, 4)
        delta[:, :, :, :2] = 1
        delta[:, :, :, 2:] = -1
        result = response_rms(delta, bins=1)
        torch.testing.assert_close(result, torch.ones_like(result))

    def test_regressor_variance_mode_returns_mean_and_log_variance(self):
        model = ResponseRegressor(7, [8, 4], output_dim=3, conditional_variance=True)
        output = model(torch.randn(5, 7))
        self.assertEqual(tuple(output.shape), (5, 6))
        self.assertTrue(model.conditional_variance)

    def test_adaptive_score_keeps_gradient_to_raw_input(self):
        classifier = build_classifier("cifar_resnet18", 3, 10)
        classifier.eval().requires_grad_(False)
        probes = [
            {"sigma_fraction": 0.015, "blend": 0.025},
            {"sigma_fraction": 0.030, "blend": 0.05},
        ]
        regressor = ResponseRegressor(458, [32, 16], 8)
        payload = {
            "probes": probes,
            "input_mean": torch.zeros(458), "input_std": torch.ones(458),
            "target_mean": torch.zeros(8), "target_std": torch.ones(8),
            "score_scaling": {"log_error_mean": torch.zeros(4), "log_error_std": torch.ones(4)},
        }
        config = {"spatial_bins": 2}
        images = torch.rand(2, 3, 32, 32, requires_grad=True)
        logits, scores = differentiable_score(
            classifier, regressor, payload, images, "cifar10", config
        )
        objective = logits[:, 0].sum() - scores.sum()
        gradient = torch.autograd.grad(objective, images)[0]
        self.assertEqual(tuple(scores.shape), (2,))
        self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
