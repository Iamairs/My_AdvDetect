import unittest
import torch
from torch import nn
from research.r009_robust_support import RobustFeatureSupport
from research.r009_robust_support.apgd import JointSurrogate,attack_batch


class RobustSupportTests(unittest.TestCase):
    def test_covariance_gradient_and_state_restore(self):
        torch.manual_seed(51)
        main=nn.Sequential(nn.Flatten(),nn.Linear(4,3)).double()
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,5),nn.Tanh(),nn.Linear(5,3)).double()
        method=RobustFeatureSupport(main,anchor,3,'3',.1).double()
        data=torch.randn(90,1,2,2,dtype=torch.double);labels=torch.arange(90)%3
        with torch.no_grad():aux,z=method.anchor_features(data)
        method.fit(z,labels)
        for c in range(3):torch.testing.assert_close(method.centers[c],z[labels==c].mean(0))
        residual=z-method.centers[labels];cov=residual.T@residual/87
        cov=.9*cov+.1*cov.trace()/5*torch.eye(5,dtype=torch.double)
        torch.testing.assert_close(method.precision,torch.linalg.inv(cov))
        x=data[:2].clone().requires_grad_();classes=torch.tensor([1,2])
        for mode in method.modes:
            self.assertTrue(torch.autograd.gradcheck(lambda q:method.score(q,classes,mode),(x,),fast_mode=True))
        with torch.no_grad():expected=method.raw(x)[2]
        state=method.state();method.centers.zero_();method.restore(state)
        with torch.no_grad():actual=method.raw(x)[2]
        torch.testing.assert_close(expected,actual)
        self.assertEqual(len(anchor[3]._forward_pre_hooks),0)
        self.assertFalse(any(p.requires_grad for p in method.parameters()))

    def test_joint_apgd_surrogate_matches_both_constraints_and_finds_valid_attack(self):
        class Family:
            def __init__(self):
                self.model=nn.Sequential(nn.Flatten(),nn.Linear(4,2)).eval()
                with torch.no_grad():
                    self.model[1].weight.copy_(torch.tensor([[-.25]*4,[.25]*4]));self.model[1].bias.copy_(torch.tensor([.5,-.5]))
                self.detector=type('Detector',(),{'anchor':self.model})()
            def evaluate(self,x,names,classes=None):
                logits=self.model(x);c=logits.argmax(1) if classes is None else classes;m=x.flatten(1).mean(1)
                return logits,{'test':torch.where(c==1,.6-m,m-.6)},{}
        family=Family();x=torch.tensor([.2,.55,.65]).view(3,1,1,1).expand(3,1,2,2).clone().requires_grad_()
        wrapper=JointSurrogate(family,'test',torch.ones(3,dtype=torch.long),0,1,1,[0,1,2])
        logits=wrapper(x);torch.testing.assert_close(logits.argmax(1),torch.tensor([0,0,1]))
        self.assertTrue(torch.autograd.grad(logits[:,1].sum(),x)[0].flatten(1).norm(dim=1).gt(0).all())
        original=torch.full((1,1,2,2),.4)
        result=attack_batch(family,'test',original,torch.tensor([0]),[0],{'threshold':0.,'score_scale':1.},
            {'epsilon':.3,'steps':20,'restarts':1,'targets':1,'classifier_scales':[1.],'seed':17})
        candidates=result['images'];pred,values,_=family.evaluate(candidates,['test'])
        good=pred.argmax(1).eq(1)&values['test'].le(0)&(candidates-original).flatten(1).abs().amax(1).le(.3+1e-6)
        self.assertTrue(good.any());self.assertTrue(candidates.min()>=0);self.assertTrue(candidates.max()<=1)


if __name__=='__main__':unittest.main()
