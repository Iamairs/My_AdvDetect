import unittest
from unittest.mock import patch
import json
import tempfile
from pathlib import Path

import numpy as np

import torch
from torch import nn

from research.r037_aspect_adaptive.core import AspectDetector, joint_attack
from research.r037_aspect_adaptive.run import verified
from advdetect.utils.artifacts import sha256_file


class Toy(nn.Module):
    def forward(self, x):
        flat = x.flatten(1)
        first = (0.5 - flat[:, 0]) * 4
        return torch.stack([first, -first], 1), [flat]


def detector():
    state = {
        "pca": [{"mean": torch.zeros(2, dtype=torch.float64),
                 "basis": torch.eye(2, dtype=torch.float64),
                 "std": torch.ones(2, dtype=torch.float64)}],
        "means": torch.tensor([[[0., 0.]], [[1., 1.]]], dtype=torch.float64),
        "bases": torch.tensor([[[[1.], [0.]]], [[[1.], [0.]]]], dtype=torch.float64),
        "sigmas": torch.full((2, 1, 1), .1, dtype=torch.float64),
        "parallel_sigma": 2.,
    }
    return AspectDetector(Toy(), state)


class AspectAdaptiveTests(unittest.TestCase):
    def test_legacy_batch_is_rescored_before_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.npz"
            np.savez_compressed(
                path, ids=np.array([0, 1]),
                images=np.array([[[[.8, .99]]], [[[.8, .9]]]], dtype=np.float64),
                predictions=np.array([1, 1]), scores=np.array([.00005, .0049005]),
            )
            path.with_suffix(".json").write_text(json.dumps({"sha256": sha256_file(path)}), encoding="utf-8")
            self.assertTrue(verified(path, [0, 1], detector(), torch.tensor([0, 0]), .00499))
            with np.load(path) as saved:
                self.assertEqual((saved["scores"] <= .00499).tolist(), [True, False])
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["legacy_verification"]["acceptance_changes"], 1)
            self.assertEqual(metadata["verification_version"], 2)
            self.assertTrue(verified(path, [0, 1]))

    def test_subset_rounding_cannot_create_a_false_full_batch_witness(self):
        model = detector()
        original_encode = model.encode

        def batch_sensitive_encode(images):
            logits, values = original_encode(images)
            if len(images) == 1:
                values = values + values.new_tensor([0., .001])
            return logits, values

        original = torch.tensor([[[[.4, .5]]], [[[.4, .5]]]], dtype=torch.float64)
        warm = torch.tensor([[[[.8, .99]]], [[[.8, .9]]]], dtype=torch.float64)
        with patch.object(model, "encode", side_effect=batch_sensitive_encode):
            result = joint_attack(
                model, original, torch.tensor([0, 0]), torch.tensor([0, 0]), [warm], .00499, 1.,
                {"epsilon": .5, "alpha_fraction": 0., "kappa": .1,
                 "profiles": [{"name": "test", "steps": 1, "targets": 1, "restarts": 1, "lambdas": [1.]}]},
                42,
            )
        self.assertEqual((result["scores"] <= .00499).tolist(), [True, False])

    def test_known_score_and_complete_input_gradient(self):
        model = detector()
        x = torch.tensor([[[[.4, .5]]]], dtype=torch.float64, requires_grad=True)
        _, value = model(x, torch.tensor([0]), torch.tensor([1]))
        self.assertAlmostEqual(float(value[0]), .205, places=12)
        gradient = torch.autograd.grad(value.sum(), x)[0]
        torch.testing.assert_close(gradient.flatten(), torch.tensor([-.4, -.5], dtype=torch.float64))

    def test_wrong_target_score_cannot_fake_actual_prediction_bypass(self):
        model = detector()
        model.means[1, 0] = torch.tensor([.4, .5], dtype=torch.float64)
        x = torch.tensor([[[[.4, .5]]]], dtype=torch.float64)
        _, counterfactual = model(x, torch.tensor([0]), torch.tensor([1]))
        self.assertAlmostEqual(float(counterfactual[0]), 0.)
        result = joint_attack(
            model, x, torch.tensor([0]), torch.tensor([0]), [x.clone()], .01, 1.,
            {"epsilon": .01, "alpha_fraction": .25, "kappa": .1,
             "profiles": [{"name": "test", "steps": 2, "targets": 1, "restarts": 1, "lambdas": [1.]}]}, 42,
        )
        self.assertEqual(result["predictions"].tolist(), [0])
        self.assertGreater(result["scores"][0], .01)
        self.assertLessEqual(float(result["linf"].max()), .01 + 1e-9)

    def test_successful_warm_start_remains_a_verified_witness(self):
        model = detector()
        x = torch.tensor([[[[.4, .5]]]], dtype=torch.float64)
        warm = torch.tensor([[[[.8, .9]]]], dtype=torch.float64)
        result = joint_attack(
            model, x, torch.tensor([0]), torch.tensor([0]), [warm], .01, 1.,
            {"epsilon": .5, "alpha_fraction": .25, "kappa": .1,
             "profiles": [{"name": "test", "steps": 2, "targets": 1, "restarts": 1, "lambdas": [1.]}]}, 42,
        )
        self.assertEqual(result["predictions"].tolist(), [1])
        self.assertLessEqual(result["scores"][0], .01)
        self.assertEqual(result["gradient_images"], 0)


if __name__ == "__main__":
    unittest.main()
