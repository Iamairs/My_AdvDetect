from pathlib import Path
import sys
import unittest
import torch
from torch import nn

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.r007_saliency_evidence.detector import SaliencyEvidenceDetector, map_statistics


class SmoothNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,2,1);self.bn1=nn.Identity();self.relu=nn.Tanh()
        for i in range(1,5):setattr(self,f'layer{i}',nn.Sequential(nn.Conv2d(2,2,1),nn.Tanh()))
        self.pool=nn.AdaptiveAvgPool2d(1);self.fc=nn.Linear(2,3)


class SaliencyEvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(47)

    def make_detector(self):
        cfg={'stages':[2,3,4],'num_classes':3,'hidden_dim':4,'epsilon':1e-6,'std_floor':.01,
             'covariance_beta':.1,'covariance_ridge':.01}
        detector=SaliencyEvidenceDetector(SmoothNet().double(),cfg).double()
        detector.fitted=True
        return detector

    def test_second_derivative_path_matches_finite_differences(self):
        detector=self.make_detector()
        x=torch.randn(1,1,4,4,dtype=torch.double,requires_grad=True)
        target=torch.tensor([1])
        def f(value):return detector.features(value,target,track_input=True)[1]
        self.assertTrue(torch.autograd.gradcheck(f,(x,),fast_mode=True,atol=1e-5,rtol=1e-3))
        for mode in ['amp','pattern','full']:
            self.assertTrue(torch.autograd.gradcheck(lambda value:detector.score(value,target,mode),(x,),fast_mode=True,atol=1e-5))

    def test_inference_and_attack_values_match_and_state_roundtrip(self):
        detector=self.make_detector();x=torch.randn(2,1,4,4,dtype=torch.double)
        target=torch.tensor([0,2])
        for mode in detector.modes:
            with torch.no_grad():inference=detector.score(x,target,mode)
            attack_x=x.clone().requires_grad_(True)
            value=detector.score(attack_x,target,mode)
            torch.testing.assert_close(inference,value)
            self.assertTrue(torch.isfinite(torch.autograd.grad(value.sum(),attack_x)[0]).all())
        restored=self.make_detector();restored.model.load_state_dict(detector.model.state_dict());restored.restore(detector.state())
        torch.testing.assert_close(detector.score(x,target),restored.score(x,target))
        self.assertFalse(any(k.startswith('model.') for k in detector.state()['parameters']))

    def test_zero_map_is_finite_and_scale_is_preserved_separately(self):
        z=torch.zeros(2,4,4,dtype=torch.double,requires_grad=True)
        value=map_statistics(z)
        self.assertTrue(torch.isfinite(value).all());self.assertTrue(torch.isfinite(torch.autograd.grad(value.sum(),z)[0]).all())
        x=torch.randn(2,4,4,dtype=torch.double)
        a=map_statistics(x);b=map_statistics(2*x)
        torch.testing.assert_close(a[:,1:],b[:,1:],atol=1e-6,rtol=1e-6)
        self.assertTrue((b[:,0]>a[:,0]).all())


if __name__=='__main__':unittest.main()
