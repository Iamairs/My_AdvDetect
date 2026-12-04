import ast
import math
import os
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import windows as wind

from advdetect.attacks.standard.scattering import ASCMRenderer, initialize_theta, smgaa_one


ROOT = Path(__file__).resolve().parents[3]


def author_namespace():
    path = ROOT/'third_party/smgaa/utils.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    # Reviewed numerical definitions only; avoid the global model-loader imports.
    body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    ns = dict(np=np, torch=torch, nn=nn, F=F, wind=wind, math=math, random=random, os=os)
    with patch.object(torch.Tensor, 'cuda', lambda self, *a, **kw: self):
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), ns)
    return ns


class Toy(nn.Module):
    def forward(self, x):
        h = x[:, :, 30:50, 30:50].mean((1, 2, 3))
        v = x[:, :, 60:80, 30:50].mean((1, 2, 3))
        return torch.stack([h, v], 1)


class ScatteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_initialization_matches_author_including_rng_and_types(self):
        ns = author_namespace(); mask = torch.zeros(88, 88); mask[10:65, 20:70] = 1
        ns['set_seed'](19)
        with patch.object(torch.Tensor, 'cuda', lambda self, *a, **kw: self):
            original, indices, types = ns['init_theta'](3, 4, mask)
        value, adjustment, value_indices = initialize_theta(3, 4, mask, 19, torch.device('cpu'))
        torch.testing.assert_close(value, original, atol=0, rtol=0)
        np.testing.assert_array_equal(indices, value_indices)
        self.assertTrue((adjustment[:, :, 3] == 0).all())
        with self.assertRaisesRegex(ValueError, 'Empty'):
            initialize_theta(1, 1, mask*0, 1, torch.device('cpu'))

    def test_renderer_value_and_gradient_match_author(self):
        ns = author_namespace()
        theta, _, _ = initialize_theta(2, 3, torch.ones(88, 88), 19, torch.device('cpu'))
        original = theta.clone().requires_grad_(True)
        with patch.object(torch.Tensor, 'cuda', lambda self, *a, **kw: self):
            expected = ns['ASCimaging'](original)
        expected_gradient = torch.autograd.grad(expected.square().sum(), original)[0]
        actual_theta = theta.clone().requires_grad_(True)
        actual = ASCMRenderer()(actual_theta)
        gradient = torch.autograd.grad(actual.square().sum(), actual_theta)[0]
        torch.testing.assert_close(actual, expected, atol=3e-7, rtol=3e-5)
        torch.testing.assert_close(gradient, expected_gradient, atol=3e-5, rtol=2e-3)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_renderer_batching_preserves_values_and_zero_scatterer(self):
        renderer = ASCMRenderer()
        theta, _, _ = initialize_theta(3, 4, torch.ones(88, 88), 21, torch.device('cpu'))
        all_at_once = renderer(theta)
        chunks = torch.cat([renderer(theta[i:i+1]) for i in range(4)])
        torch.testing.assert_close(all_at_once, chunks, atol=2e-7, rtol=2e-5)
        theta[:, :, 0] = 0
        self.assertEqual(float(renderer(theta).abs().max()), 0.)

    def test_attack_microbatch_and_reconstruction(self):
        cfg = dict(population=3, steps=3, scatterers=2, microbatch=3, render_crop_size=128,
                   suppression=1., stop_true_probability=0.)
        torch.manual_seed(23); image = torch.rand(1, 1, 128, 128)
        renderer, model = ASCMRenderer(), Toy().eval()
        first, info = smgaa_one(model, image, 0, cfg, seed=11, renderer=renderer)
        cfg['microbatch'] = 1
        second, _ = smgaa_one(model, image, 0, cfg, seed=11, renderer=renderer)
        torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(first, (image + renderer(info['theta'])).clamp(0, 1), atol=0, rtol=0)
        self.assertGreaterEqual(float(first.min()), 0.)
        self.assertLessEqual(float(first.max()), 1.)
        self.assertTrue((info['theta'] >= renderer.low).all() and (info['theta'] <= renderer.high).all())


if __name__ == '__main__':
    unittest.main()
