import math
import unittest
import torch
from torch import nn
from research.r015_sar_benchmark.robust_anchor import RobustReferenceConfidence


class RobustControlsTest(unittest.TestCase):
    def test_primary_category_and_closed_form_input_gradient(self):
        primary=nn.Sequential(nn.Flatten(),nn.Linear(4,2,bias=False))
        anchor=nn.Sequential(nn.Flatten(),nn.Linear(4,2,bias=False))
        with torch.no_grad():
            primary[1].weight.copy_(torch.tensor([[2.,0,0,0],[-2.,0,0,0]]))
            anchor[1].weight.copy_(torch.tensor([[-1.,0,0,0],[1.,0,0,0]]))
        detector=RobustReferenceConfidence(primary,anchor).eval().requires_grad_(False)
        x=torch.full((1,1,2,2),.3,requires_grad=True)
        logits,score=detector(x)
        self.assertEqual(int(logits.argmax(1)),0)
        self.assertEqual(int(anchor(x).argmax(1)),1)
        self.assertAlmostEqual(float(score),math.log1p(math.exp(.6)),places=6)
        gradient=torch.autograd.grad(score.sum(),x)[0].flatten()
        self.assertAlmostEqual(float(gradient[0]),2/(1+math.exp(-.6)),places=6)
        torch.testing.assert_close(gradient[1:],torch.zeros(3))


if __name__=='__main__':
    unittest.main()
