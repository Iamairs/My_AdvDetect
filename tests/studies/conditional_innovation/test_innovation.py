import unittest
import torch
from torch import nn
from research.r010_conditional_innovation import ConditionalLogitInnovation


class InnovationTests(unittest.TestCase):
    def test_ridge_equations_full_input_gradients_and_state(self):
        torch.manual_seed(71)
        main=nn.Sequential(nn.Flatten(),nn.Linear(4,3)).double()
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,5),nn.Tanh(),nn.Linear(5,3)).double()
        method=ConditionalLogitInnovation(main,anchor,3,5,'3',.01,.1).double()
        images=torch.randn(90,1,2,2,dtype=torch.double)
        with torch.no_grad():z=anchor[:3](images);logits=main(images)
        method.fit(z,logits)
        design=(z-z.mean(0))/z.std(0,unbiased=False)
        lhs=(design.T@design+.9*torch.eye(5,dtype=torch.double))@method.coefficient
        torch.testing.assert_close(lhs,design.T@(logits-logits.mean(0)))
        x=images[:2].clone().requires_grad_();classes=torch.tensor([1,2])
        for mode in method.modes:
            self.assertTrue(torch.autograd.gradcheck(lambda t:method.score(t,classes,mode),(x,),fast_mode=True))
        with torch.no_grad():expected=method.raw(x)[2]
        state=method.state();method.coefficient.zero_();method.restore(state)
        with torch.no_grad():actual=method.raw(x)[2]
        torch.testing.assert_close(expected,actual);self.assertEqual(len(anchor[3]._forward_pre_hooks),0)
        self.assertFalse(any(p.requires_grad for p in method.parameters()))


if __name__=='__main__':unittest.main()
