"""Sanity checks on the model and exchange loss without using any benchmark image."""
import unittest

import torch
from torch.nn import functional as F
from model061 import N, ImageScore, haar, objective


class NetworkTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(61)
        self.x = torch.rand(3,1,32,32)

    def test_haar_inverse(self):
        low, h = haar(self.x)
        c = low*N["std"]+N["mean"]
        u,v,w = (h*N["detail_scale"]*.5).chunk(3,1)
        y = torch.cat((c+u+v+w,c-u+v-w,c+u-v-w,c-u-v+w),1)
        torch.testing.assert_close(F.pixel_shuffle(y,2),self.x)

    def test_single(self):
        counts = set()
        for name in N["branches"]:
            model = ImageScore(name)
            counts.add(sum(p.numel() for p in model.parameters()))
            torch.testing.assert_close(model(self.x)[:1],model(self.x[:1]),rtol=1e-5,atol=1e-6)
        self.assertEqual(len(counts),1)

    def test_fixed_is_concat(self):
        model = ImageScore("plain")
        lo,hi = haar(self.x)
        w = torch.cat((model.context.weight,model.detail.weight),1)
        z = F.conv2d(torch.cat((lo,hi),1), w, model.context.bias,padding=1)
        torch.testing.assert_close(model(self.x),model.head(z).mean((1,2,3)))

    def test_supervision(self):
        s = torch.randn(4,10,requires_grad=True)
        l0 = objective(s,0)[0]
        l1 = objective(s,1)[0]
        grad0 = torch.autograd.grad(l0,s)[0]
        grad1 = torch.autograd.grad(l1,s)[0]
        self.assertTrue((grad0[:,6:]==0).all())
        self.assertTrue((grad1[:,6:8]<0).all() and (grad1[:,8:]>0).all())
        torch.testing.assert_close(grad1[:,:6],grad0[:,:6])
        shift = torch.zeros_like(s)
        shift[:,6:] = torch.tensor([4,7,2,9])
        torch.testing.assert_close(objective(s+shift,1)[0],l1)


if __name__=="__main__":
    unittest.main()
