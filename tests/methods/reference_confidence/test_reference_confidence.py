"""独立部署公式与研究分数、输入梯度等价，避免导出时切断梯度。"""
import unittest
from pathlib import Path
import sys
import torch
from torch import nn
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.detectors.proposed.reference_confidence import ReferenceConfidenceDetector
from research.r010_conditional_innovation import ConditionalLogitInnovation
from research.r010_conditional_innovation.controls import ConfidenceControls


class ReferenceConfidenceTests(unittest.TestCase):
    def test_score_gradient_state_and_hook_cleanup(self):
        torch.manual_seed(113)
        model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3)).double()
        anchor = nn.Sequential(nn.Flatten(), nn.Linear(4, 5), nn.Tanh(), nn.Linear(5, 3)).double()
        old = ConditionalLogitInnovation(model, anchor, 3, 5, '3').double()
        images = torch.randn(80, 1, 2, 2, dtype=torch.double)
        with torch.no_grad():
            old.fit(anchor[:3](images), model(images))
            controls = ConfidenceControls().double()
            controls.fit(model(images), old.raw(images)[2])
        new = ReferenceConfidenceDetector(model, anchor, 5, 3, '3').double()
        state = new.state()
        for name in ('feature_mean', 'feature_std', 'coefficient', 'logit_mean'):
            state['buffers'][name] = getattr(old, name).clone()
        state['buffers']['component_mean'] = controls.mean.clone()
        state['buffers']['component_std'] = controls.std.clone()
        new.restore(state)
        new.fit_cached(anchor[:3](images), model(images), ridge=.01)
        for name in new.fitted_names:
            torch.testing.assert_close(new.state()['buffers'][name], state['buffers'][name], rtol=0, atol=0)
        x = images[:2].clone().requires_grad_()
        for classes in (None, torch.tensor([1, 2])):
            logits, _, raw = old.raw(x, classes)
            expected = controls.scores(logits, raw, classes)['simple_confidence_max']
            actual = new.score(x, classes)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            a = torch.autograd.grad(actual.sum(), x)[0]
            b = torch.autograd.grad(expected.sum(), x)[0]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertGreater(a.abs().max().item(), 0)
            self.assertTrue(torch.autograd.gradcheck(lambda v: new.score(v, classes), (x,), fast_mode=True))
        saved = new.state()
        new.coefficient.zero_()
        new.restore(saved)
        torch.testing.assert_close(new.score(x), controls.scores(*[old.raw(x)[i] for i in (0, 2)])['simple_confidence_max'])
        self.assertEqual(len(anchor[3]._forward_pre_hooks), 0)
        self.assertFalse(any(p.requires_grad for p in new.parameters()))
        invalid = new.state(); invalid['buffers']['component_std'][0] = 0
        with self.assertRaises(ValueError):
            new.restore(invalid)


if __name__ == '__main__':
    unittest.main()
