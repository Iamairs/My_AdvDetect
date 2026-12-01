import unittest
import sys
from pathlib import Path
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))

from research.r014_reference_support.detector import fit_gaussian_support, support_values


class ReferenceSupportTests(unittest.TestCase):
    def test_competitive_gap_and_distance_match_definitions(self):
        torch.manual_seed(27)
        labels = torch.arange(3).repeat_interleave(12)
        values = torch.randn(36, 5) + 3 * torch.nn.functional.one_hot(labels, 5)
        state = fit_gaussian_support(values, labels, 3)
        x = values[:4].clone().requires_grad_(True)
        classes = torch.tensor([0, 1, 2, 0])
        gap, distance, scores = support_values(x, state, classes)
        z = (x - state['mean']) / state['std']
        competitor = scores.masked_fill(torch.nn.functional.one_hot(classes, 3).bool(), -torch.inf).amax(1)
        expected_gap = competitor - scores.gather(1, classes[:, None]).squeeze(1)
        selected_distance = ((z - state['centers'][classes]) @ state['precision'] *
                             (z - state['centers'][classes])).sum(1) / z.shape[1]
        torch.testing.assert_close(gap, expected_gap)
        torch.testing.assert_close(distance, selected_distance)
        gradient = torch.autograd.grad((gap + distance).sum(), x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().max().item(), 0)

    def test_no_missing_classes_or_invalid_shrinkage(self):
        with self.assertRaises(ValueError):
            fit_gaussian_support(torch.randn(5, 3), torch.zeros(5, dtype=torch.long), 2)
        with self.assertRaises(ValueError):
            fit_gaussian_support(torch.randn(5, 3), torch.zeros(5, dtype=torch.long), 1, 0)
