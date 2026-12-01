import sys
import unittest
from pathlib import Path

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.models.backbones import build_classifier
from advdetect.detectors.baselines.lr import LayerRegressionDetector
from research.r013_lr_resnet18_sweep.core import FeatureExtractor, SweepLR, update_candidates, joint_pgd


class LRSweepTests(unittest.TestCase):
    def test_official_adapter_parity_and_detector_score_gradient(self):
        torch.manual_seed(13)
        model = build_classifier('cifar_resnet18', 3, 10).eval().requires_grad_(False)
        layers = [f'layer{i}.1.conv2' for i in (1, 2, 3)]
        reference = LayerRegressionDetector(model, {'input_size': [1,3,32,32], 'selected_layers': layers, 'hidden_dim': 8}, torch.device('cpu'))
        candidate = SweepLR(model, layers, 'cifar10', reference.selection['input_dim'], 8)
        candidate.regressor.load_state_dict(reference.regressor.state_dict())
        candidate.eval().requires_grad_(False)
        reference.fitted = True
        x = torch.rand(2,3,32,32, requires_grad=True)
        values = candidate(x)[1]
        torch.testing.assert_close(values, reference.score(x), rtol=1e-6, atol=1e-7)
        gradient = torch.autograd.grad(values.sum(), x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)
        for module in model.modules():
            self.assertEqual(len(module._forward_hooks), 0)

    def test_successful_candidate_cannot_be_replaced_by_correct_one(self):
        image = torch.zeros(1,1,1,1)
        logits = torch.tensor([[0.,1.]])
        score = torch.tensor([100.])
        update_candidates(image, logits, score, torch.ones_like(image), torch.tensor([[100.,0.]]), torch.tensor([0.]), torch.tensor([0]))
        self.assertEqual(int(logits.argmax(1)), 1)
        self.assertEqual(float(score), 100.)

    def test_joint_attack_retains_pixel_valid_accepted_witness(self):
        class Toy(torch.nn.Module):
            def forward(self, x):
                z = x.flatten(1).mean(1)
                return torch.stack((.5-z, z-.5),1), (z-.75).square()
        detector = Toy()
        x = torch.tensor([[[[.4]]]])
        cfg = {'epsilon': .4, 'steps': 20, 'step_size': .04, 'targets': 1, 'lambdas': [.1,1.], 'restarts': 1, 'kappa': 0., 'acceptance_slack': 0.}
        adv, logits, scores, trace = joint_pgd(detector,x,torch.tensor([0]),x,{'threshold': .02,'score_scale': .1},cfg,42)
        self.assertEqual(int(logits.argmax(1)),1)
        self.assertLessEqual(float(scores),.02)
        self.assertLessEqual(float((adv-x).abs().max()),.400001)
        self.assertGreater(trace['accepted_errors'],0)


if __name__ == '__main__':
    unittest.main()
