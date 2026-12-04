import ast
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from advdetect.attacks.standard.sar import sraw, tps_grid
from advdetect.detectors.baselines.sar import FeatureSqueezingDetector, lid_mle
from advdetect.optimization.simplex import simplex_value, FixedSimplexQP
from research.r015_sar_benchmark.core import paired_metrics
from research.r015_sar_benchmark.dofa import DoFADetector, scan_regions


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 3, padding=1)

    def forward_with_stages(self, x):
        h = self.conv(x).relu()
        return h.mean((2, 3)), [h, h, h, h]

    def forward(self, x):
        return self.forward_with_stages(x)[0]


class NumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_envelope_gradient_matches_finite_difference(self):
        torch.manual_seed(1)
        bank = torch.randn(3, 4, dtype=torch.float64)
        a = (bank @ bank.T + .1 * torch.eye(3, dtype=bank.dtype))[None]
        x = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
        def objective(v):
            return simplex_value(a, v @ bank.T, v.square().sum(1), 6000, 1e-10)[0]
        value = objective(x)
        gradient = torch.autograd.grad(value.sum(), x)[0]
        for column in range(4):
            shift = torch.zeros_like(x)
            shift[0, column] = 1e-5
            finite = (objective(x.detach() + shift) - objective(x.detach() - shift)) / 2e-5
            self.assertAlmostEqual(float(finite), float(gradient[0, column]), places=5)

    def test_lid_positive_neighbors_and_gradient(self):
        reference = torch.tensor([[0., 0.], [1., 0.], [2., 0.], [3., 0.], [4., 0.]])
        query = reference[:1].clone().requires_grad_(True)
        value = lid_mle(query, reference, 3)
        expected = -3 / np.log(np.array([1., 2., 3.]) / 3).sum()
        self.assertAlmostEqual(float(value[0]), expected, places=5)
        self.assertTrue(torch.isfinite(torch.autograd.grad(value.sum(), query)[0]).all())

    def test_osqp_value_and_gradient_match_converged_projected_solver(self):
        torch.manual_seed(33)
        bank=torch.randn(5,4,dtype=torch.float64)
        gram=(bank@bank.T+.01*torch.eye(5,dtype=bank.dtype))[None]
        x=torch.randn(2,4,dtype=bank.dtype,requires_grad=True)
        linear=x@bank.T;constant=x.square().sum(1)
        accelerated=FixedSimplexQP(gram)
        exact,w,gap,_=accelerated.value(gram.expand(2,-1,-1),linear,constant,torch.zeros(2,dtype=torch.long))
        reference=simplex_value(gram.expand(2,-1,-1),linear,constant,10000,1e-9)[0]
        torch.testing.assert_close(exact,reference,atol=1e-7,rtol=1e-7)
        actual_grad=torch.autograd.grad(exact.sum(),x,retain_graph=True)[0]
        expected_grad=torch.autograd.grad(reference.sum(),x)[0]
        torch.testing.assert_close(actual_grad,expected_grad,atol=1e-6,rtol=1e-6)
        self.assertLess(float(gap.max()),1e-7)

    def test_fs_bpda_preserves_true_forward(self):
        torch.manual_seed(2)
        model = TinyModel().eval()
        detector = FeatureSqueezingDetector(model)
        x = torch.rand(2, 1, 8, 8, requires_grad=True)
        detector.bpda = False
        original = detector(x)[1].detach()
        detector.bpda = True
        score = detector(x)[1]
        torch.testing.assert_close(score.detach(), original)
        self.assertGreater(float(torch.autograd.grad(score.sum(), x)[0].abs().sum()), 0)

    def test_dofa_iqr_translation_equivalence_and_input_gradient(self):
        torch.manual_seed(3)
        detector = DoFADetector(TinyModel().eval(), {'stages': [2, 3, 4], 'scan_batch_size': 4}, [3, 3, 1, 2])
        x = torch.rand(1, 1, 8, 8, requires_grad=True)
        vector = detector.vector(x)
        regions = scan_regions(8, 8, 3, 3, 1)
        original, maps = detector.model.forward_with_stages(x)
        responses = []
        for y0, y1, x0, x1 in regions:
            mask = torch.ones_like(x)
            mask[:, :, y0:y1, x0:x1] = 0
            _, hidden = detector.model.forward_with_stages(x * mask)
            responses.append(torch.cat([(maps[i] - hidden[i]).flatten(1) for i in (2, 3)], 1))
        explicit = torch.cat(responses)
        expected = torch.quantile(explicit, .75, dim=0) - torch.quantile(explicit, .25, dim=0)
        torch.testing.assert_close(vector[0], expected)
        self.assertGreater(float(torch.autograd.grad(vector.sum(), x)[0].abs().sum()), 0)

    def test_metric_empty_success_is_null_and_operational_fpr_separate(self):
        m = paired_metrics([0., 1.], [2., 3.], [0, 1], [[1, 0], [0, 1]], [[1, 0], [0, 1]], .5)
        self.assertEqual(m['auroc_all'], 1.)
        self.assertIsNone(m['auroc_clean_correct_vs_successful'])
        self.assertEqual(m['clean_fpr_all'], .5)

    def test_sraw_matches_unmodified_author_routines(self):
        path = Path(__file__).resolve().parents[3] / 'third_party/sar_atr_transattack/attack/sraw.py'
        if not path.is_file():
            self.skipTest('Author source not installed')
        # Load only reviewed function/class definitions, without executing the
        # repository's unrelated training/model imports.
        source = ast.parse(path.read_text(encoding='utf-8'))
        selected = [node for node in source.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
        class Base:
            def __init__(self, model, image, epsilon, alpha, steps, target, decay, random_start, norm, device):
                self.model, self.steps, self.target, self.decay, self.device = model, steps, target, decay, device
        namespace = {'torch': torch, 'nn': nn, 'np': np, 'MIFGSMAttack': Base, 'tqdm': lambda x: x}
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
        torch.manual_seed(8)
        model = TinyModel().eval()
        images, labels = torch.rand(1, 1, 12, 12), torch.tensor([0])
        cfg = {'mesh_height': 3, 'mesh_width': 3, 'center_noise_scale': .3, 'edge_noise_scale': .5,
               'steps': 2, 'rho': .01, 'decay': 1., 'initial_std_scale': .05}
        displacement = torch.randn(3, 3, 2) * .001
        author = namespace['SRAWAttack'](model, steps=2, num_warping=3, device=torch.device('cpu'))
        grid = author.grid_points_src()
        target = author.grid_points_trg(displacement)
        expected = namespace['TPS']((12, 12), torch.device('cpu'))(grid[None], target[None])
        torch.testing.assert_close(tps_grid(12, 12, displacement), expected, atol=1e-5, rtol=1e-5)
        torch.manual_seed(9)
        reference = author.perturb_batch(images, labels)
        torch.manual_seed(9)
        adapted, control = sraw(model, images, labels, cfg)
        torch.testing.assert_close(adapted, reference, atol=2e-5, rtol=2e-5)
        self.assertTrue(torch.isfinite(adapted).all())
        self.assertGreaterEqual(float(adapted.min()), 0.)
        self.assertLessEqual(float(adapted.max()), 1.)

    def test_robust_anchor_keeps_primary_decision_and_input_gradients(self):
        from torchvision.models import resnet18
        from torch.utils.data import TensorDataset
        from advdetect.models.mstar import MstarResNet18
        from research.r015_sar_benchmark.robust_anchor import RobustAnchoredCSRD
        torch.manual_seed(41)
        net=resnet18(num_classes=2)
        net.conv1=nn.Conv2d(1,64,7,2,3,bias=False)
        payload={'state_dict':net.state_dict(),'class_names':['a','b'],
                 'normalization_mean':.5,'normalization_std':.2}
        primary=MstarResNet18(payload).eval().requires_grad_(False)
        anchor=MstarResNet18(payload).eval().requires_grad_(False)
        with torch.no_grad():
            primary.backbone.fc.bias.copy_(torch.tensor([100.,0.]))
            anchor.backbone.fc.bias.copy_(torch.tensor([0.,100.]))
        config={'stages':[2,3,4],'spatial_grid':1,'pca_dim':2,'references_per_class':2,
                'eta':.001,'layer_weights':[1/3]*3,'solver_backend':'osqp',
                'solver_steps':500,'final_solver_steps':2000,'adaptive_solver_steps':500,'gap_tolerance':1e-4}
        detector=RobustAnchoredCSRD(primary,anchor,config,torch.device('cpu'))
        images=torch.rand(8,1,32,32)
        labels=torch.tensor([0,1]*4)
        detector.fit(TensorDataset(images,labels,torch.arange(8)),
                     {'seed':41,'batch_size':4,'num_workers':0,'model':{'num_classes':2}})
        x=torch.rand(1,1,32,32,requires_grad=True)
        logits,score=detector(x)
        self.assertEqual(int(logits.argmax(1)),0)
        self.assertEqual(int(anchor(x).argmax(1)),1)
        torch.testing.assert_close(logits,primary(x))
        gradient=torch.autograd.grad(score.sum(),x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()),0.)


if __name__ == '__main__':
    unittest.main()
