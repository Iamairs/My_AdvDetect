"""固定上游架构的严格加载、输入梯度及无RobustBench依赖检查。"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.models.robust_reference import build_reference_architecture, load_reference, PROFILE
from advdetect.utils.artifacts import sha256_file


class ReferenceAssetTests(unittest.TestCase):
    def test_gradient_diagnostic_restores_backend_even_on_error(self):
        from scripts.methods.reference_confidence.export import deterministic_gradient_validation
        original=(torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark)
        with self.assertRaisesRegex(RuntimeError,'diagnostic interrupted'):
            with deterministic_gradient_validation():
                self.assertTrue(torch.backends.cudnn.deterministic)
                self.assertFalse(torch.backends.cudnn.benchmark)
                raise RuntimeError('diagnostic interrupted')
        self.assertEqual(original,(torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark))

    def test_strict_asset_loading_without_registry_and_input_gradient(self):
        torch.manual_seed(131); torch.set_num_threads(2)
        expected = build_reference_architecture().eval().requires_grad_(False)
        (ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='reference_loader_test_', dir=ROOT/'tmp') as folder:
            path=Path(folder)/'state.pt'
            torch.save({'state_dict':{'module.'+name:value for name,value in expected.state_dict().items()}},path)
            config={'anchor':{**PROFILE,'checkpoint':str(path)}}
            with patch.dict(sys.modules,{'robustbench':None}):
                actual=load_reference(config,expected_sha256=sha256_file(path))
            images=torch.rand(2,3,32,32,requires_grad=True)
            a=expected(images);b=actual(images)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            ga=torch.autograd.grad(a.square().sum(),images)[0];gb=torch.autograd.grad(b.square().sum(),images)[0]
            torch.testing.assert_close(ga,gb,rtol=0,atol=0)
            self.assertGreater(gb.abs().max().item(),0)
            self.assertFalse(any(p.requires_grad for p in actual.parameters()))
            with self.assertRaises(ValueError):load_reference(config,expected_sha256='0'*64)
            with self.assertRaises(ValueError):load_reference({'anchor':{**config['anchor'],'threat_model':'L2'}})


if __name__=='__main__':
    unittest.main()
