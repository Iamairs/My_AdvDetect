from __future__ import annotations

import sys
from pathlib import Path
import unittest

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies" / "sar_layer_fusion"))
from advdetect.models.backbones import build_classifier
from evaluate_cross_probe_adaptive_pgd import differentiable_scores
from run_cross_probe_response import CrossProbeRegressor


class CrossProbeResponseTests(unittest.TestCase):
    def test_cross_probe_regressor_has_requested_output_shape(self):
        model = CrossProbeRegressor(32, 8, [16, 8])
        output = model(torch.randn(4, 32))
        self.assertEqual(tuple(output.shape), (4, 8))

    def test_adaptive_score_keeps_full_gradient_to_raw_input(self):
        classifier = build_classifier("cifar_resnet18", 3, 10)
        classifier.eval().requires_grad_(False)
        regressor = CrossProbeRegressor(460, 8, [16]).eval().requires_grad_(False)
        payload = {
            "probes": [
                {"sigma_fraction": 0.015, "blend": 0.025},
                {"sigma_fraction": 0.030, "blend": 0.05},
            ],
            "spatial_bins": 2,
            "input_mean": torch.zeros(460), "input_std": torch.ones(460),
            "target_mean": torch.zeros(8), "target_std": torch.ones(8),
        }
        images = torch.rand(2, 3, 32, 32, requires_grad=True)
        logits, scores = differentiable_scores(
            classifier, regressor, payload, images, "cifar10"
        )
        gradient = torch.autograd.grad((logits[:, 0] - scores).sum(), images)[0]
        self.assertEqual(tuple(scores.shape), (2,))
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
