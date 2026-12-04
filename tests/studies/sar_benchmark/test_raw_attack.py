import unittest
import torch
from research.r015_sar_benchmark.fusion import LinearRank
from research.r015_sar_benchmark.raw_attack import inverse_rank


class RawAttackTest(unittest.TestCase):
    def test_raw_threshold_is_equivalent_including_both_tails(self):
        mapping=LinearRank(torch.tensor([0.,0.,1.,3.,4.])).double()
        x=torch.linspace(-2,6,121,dtype=torch.double)
        for tau in [-.2,.5,.975,1.2]:
            threshold=inverse_rank(mapping,tau)
            torch.testing.assert_close(mapping(threshold),torch.tensor(tau,dtype=torch.double))
            self.assertTrue(torch.equal(mapping(x)<=tau,x<=threshold))

    def test_target_conditioned_reference_branch_retains_input_gradient(self):
        from torch import nn
        from torch.utils.data import TensorDataset
        from torchvision.models import resnet18
        from advdetect.models.mstar import MstarResNet18
        from research.r015_sar_benchmark.core import CSRDAdapter
        from research.r015_sar_benchmark.fusion import CSRDQuantileFusion
        from research.r015_sar_benchmark.raw_attack import RawAcceptanceProxy
        torch.set_num_threads(2);torch.manual_seed(53)
        net=resnet18(num_classes=2);net.conv1=nn.Conv2d(1,64,7,2,3,bias=False)
        payload={'state_dict':net.state_dict(),'class_names':['a','b'],'normalization_mean':.5,'normalization_std':.2}
        primary=MstarResNet18(payload).double().eval().requires_grad_(False)
        anchor=MstarResNet18(payload).double().eval().requires_grad_(False)
        with torch.no_grad():
            primary.backbone.fc.bias.copy_(torch.tensor([20.,0.]))
            anchor.backbone.fc.bias.copy_(torch.tensor([0.,1.]))
        config={'stages':[2,3,4],'spatial_grid':1,'pca_dim':2,'references_per_class':2,'eta':.001,
                'layer_weights':[1/3]*3,'solver_backend':'osqp','solver_steps':500,
                'final_solver_steps':2000,'adaptive_solver_steps':500,'gap_tolerance':1e-4}
        base=CSRDAdapter(primary,config,torch.device('cpu'))
        fit=torch.rand(8,1,32,32,dtype=torch.double)
        base.fit(TensorDataset(fit,torch.tensor([0,1]*4),torch.arange(8)),
                 {'seed':53,'batch_size':4,'num_workers':0,'model':{'num_classes':2}})
        fusion=CSRDQuantileFusion(base,anchor,torch.tensor([-2.,-1.]),torch.tensor([-3.,-2.])).double().eval()
        proxy=RawAcceptanceProxy(fusion,.5).double().eval().requires_grad_(False)
        x=(.2+.6*torch.rand(1,1,32,32,dtype=torch.double)).requires_grad_(True)
        target=torch.tensor([1]);out,value=proxy.for_classes(x,target)
        self.assertEqual(int(out.argmax(1)),0)
        self.assertNotAlmostEqual(float(value),float(proxy.for_classes(x,torch.tensor([0]))[1]),places=4)
        gradient=torch.autograd.grad(value.sum(),x)[0]
        self.assertGreater(float(gradient.abs().sum()),0.)
        for _ in range(3):
            direction=torch.randn_like(x);direction/=direction.norm()
            epsilon=1e-4
            with torch.no_grad():
                plus=proxy.for_classes(x+epsilon*direction,target)[1]
                minus=proxy.for_classes(x-epsilon*direction,target)[1]
            expected=(plus-minus)/(2*epsilon)
            actual=(gradient*direction).sum().reshape_as(expected)
            torch.testing.assert_close(actual,expected,atol=2e-3,rtol=.08)


if __name__=='__main__':
    unittest.main()
