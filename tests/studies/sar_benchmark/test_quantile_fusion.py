import unittest
import torch
from torch import nn
from research.r015_sar_benchmark.fusion import LinearRank,CSRDQuantileFusion


class QuantileFusionTest(unittest.TestCase):
    def test_interpolation_and_both_tail_gradients_are_real(self):
        rank=LinearRank(torch.tensor([0.,1.,2.,3.])).double()
        x=torch.tensor([-1.,.5,4.],dtype=torch.double,requires_grad=True)
        expected=torch.tensor([-.125,.25,1.125],dtype=torch.double)
        torch.testing.assert_close(rank(x),expected)
        gradient=torch.autograd.grad(rank(x).sum(),x)[0]
        torch.testing.assert_close(gradient,torch.full_like(x,.25))
        torch.autograd.gradcheck(rank,(x,),eps=1e-6,atol=1e-6)

    def test_ties_have_midrank_without_zero_width_intervals(self):
        rank=LinearRank(torch.tensor([0.,0.,1.,2.]))
        torch.testing.assert_close(rank(torch.tensor([0.])),torch.tensor([.25]))
        x=torch.tensor([.3,3.],requires_grad=True)
        g=torch.autograd.grad(rank(x).sum(),x)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertTrue((g>0).all())

    def test_complete_fusion_gradient_in_both_dominant_branches(self):
        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.model=nn.Sequential(nn.Flatten(),nn.Linear(4,2))
                with torch.no_grad():
                    self.model[1].weight.zero_();self.model[1].bias.copy_(torch.tensor([1.,0.]))
            def forward(self,x):
                return self.model(x),x.flatten(1)[:,0]
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,2,bias=False))
        with torch.no_grad():
            anchor[1].weight.copy_(torch.tensor([[0.,1.,0.,0.],[0.,-1.,0.,0.]]))
        detector=CSRDQuantileFusion(Base(),anchor,torch.tensor([0.,.2,.4,.6]),torch.tensor([0.,.25,.5,1.])).double().eval().requires_grad_(False)
        for value in [.1,.9]:
            x=torch.full((1,1,2,2),value,dtype=torch.double,requires_grad=True)
            torch.autograd.gradcheck(lambda z:detector(z)[1],(x,),eps=1e-6,atol=1e-5)
            g=torch.autograd.grad(detector(x)[1].sum(),x)[0].flatten()
            if value==.1:
                self.assertEqual(float(g[0]),0.)
                self.assertLess(float(g[1]),0.)
            else:
                self.assertAlmostEqual(float(g[0]),1.25,places=5)
                self.assertEqual(float(g[1]),0.)


if __name__=='__main__':
    unittest.main()
