import unittest
import torch
from torch import nn
from research.r010_conditional_innovation.heteroscedastic import HeteroscedasticInnovation


class ConditionalNoiseTests(unittest.TestCase):
    def test_constant_noise_matches_shared_covariance_and_scale_path_has_input_gradient(self):
        torch.manual_seed(81)
        main=nn.Sequential(nn.Flatten(),nn.Linear(4,3)).double()
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,5),nn.Tanh(),nn.Linear(5,3)).double()
        model=HeteroscedasticInnovation(main,anchor,3,5,'3',variance_hidden=4).double()
        data=torch.randn(90,1,2,2,dtype=torch.double)
        with torch.no_grad():z=anchor[:3](data);y=main(data)
        model.fit(z,y);model.configure_noise()
        with torch.no_grad():raw=model.raw(data[:2])[2]
        torch.testing.assert_close(raw[:,3],raw[:,6],rtol=1e-9,atol=1e-9)
        with torch.no_grad():model.variance_head[-1].weight.normal_(0,.1)
        x=data[:2].clone().requires_grad_();classes=torch.tensor([1,2])
        for mode in model.extra_modes:
            self.assertTrue(torch.autograd.gradcheck(lambda t:model.score(t,classes,mode),(x,),fast_mode=True))
        coefficients=model.coefficient.clone();model.coefficient.zero_()
        features=z[:2].clone().requires_grad_()
        raw=model.raw_from_cache(y[:2],anchor(data[:2]),features,classes)
        grad=torch.autograd.grad(raw[:,6].sum(),features)[0]
        self.assertTrue(grad.norm()>0)
        model.coefficient.copy_(coefficients)
        state=model.state();model.variance_head[-1].weight.zero_();model.restore(state)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))


if __name__=='__main__':unittest.main()
