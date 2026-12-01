from pathlib import Path
import sys
import unittest
import torch
from torch import nn

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.r008_robust_anchor.detector import RobustAnchorDetector
from research.r008_robust_anchor.guard import BudgetGuard


class FakeSaliency(nn.Module):
    def features(self,x,classes=None,track_input=False):
        v=x.flatten(1)
        return torch.stack([v[:,0],-v[:,0]],1),v
    def score_features(self,features,classes,mode):return features.square().mean(1)


class RobustAnchorTests(unittest.TestCase):
    def test_both_branches_and_maximum_have_exact_input_derivatives(self):
        torch.manual_seed(8)
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,2)).double()
        d=RobustAnchorDetector(anchor,FakeSaliency()).double()
        x=torch.randn(2,1,2,2,dtype=torch.double,requires_grad=True)
        c=torch.tensor([0,1])
        for mode in d.modes:
            self.assertTrue(torch.autograd.gradcheck(lambda x:d.score(x,c,mode),(x,),fast_mode=True))
        raw=d.raw(x,c)[2]
        torch.testing.assert_close(d.score_from_raw(raw,'fusion_max'),torch.maximum(raw[:,0],raw[:,1]))
        self.assertFalse(any(p.requires_grad for p in d.anchor.parameters()))

    def test_budget_guard_is_exact_intersection_and_differentiable(self):
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,2)).double()
        detector=RobustAnchorDetector(anchor,FakeSaliency()).double()
        detector.component_std.copy_(torch.tensor([2.,3.],dtype=torch.double))
        guard=BudgetGuard(detector,.7,.2).double()
        raw=torch.tensor([[.6,.1],[.8,.1],[.6,.3],[.8,.3]],dtype=torch.double,requires_grad=True)
        result=guard.score_raw(raw)
        torch.testing.assert_close(result.le(0),torch.tensor([True,False,False,False]))
        self.assertTrue(torch.autograd.gradcheck(guard.score_raw,(raw,),fast_mode=True))
        self.assertFalse((result.le(0)&raw[:,0].gt(.7)).any())


if __name__=='__main__':unittest.main()
