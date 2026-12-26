"""CPU-only synthetic tests. No private data or trained checkpoints required."""
import unittest

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from common052 import D, K
from fit052 import fit_one, views
from response052 import Probe, orthogonal
from score052 import method_scores


class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet18(weights=None,num_classes=10)
        self.backbone.conv1 = nn.Conv2d(1,64,7,stride=2,padding=3,bias=False)

    def forward(self,x):
        return self.backbone(x)


class Responses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(52)
        cls.probe=Probe(TinyResNet().eval().requires_grad_(False).double())
        cls.image=torch.rand((2,1,32,32),dtype=torch.double)

    def test_norm_and_orientation(self):
        w = torch.randn(6,5,3,3,dtype=torch.double)
        v = orthogonal(w,torch.Generator().manual_seed(2))
        torch.testing.assert_close((w*v).flatten(1).sum(1), torch.zeros(6,dtype=w.dtype))
        torch.testing.assert_close(w.norm(), v.norm())
        torch.testing.assert_close(w.flatten(1).norm(dim=1),v.flatten(1).norm(dim=1))

    def test_joint_and_literal_filters(self):
        x=self.image
        p=self.probe
        v = torch.randn(2,2,D,dtype=x.dtype)*.01
        before=p.net(x)
        z,h=p.virtual(x,v)
        true=torch.cat([p.explicit(x[i:i+1],v[i]) for i in range(len(x))])
        torch.testing.assert_close(z,true,atol=1e-11,rtol=1e-11)
        torch.testing.assert_close(p.net.backbone.fc(h),z)
        torch.testing.assert_close(before,p.net(x),atol=0,rtol=0)
        self.assertTrue(all(not m._forward_hooks for m in p.layers))

    def test_jacobian_and_batch_independence(self):
        x=self.image
        p=self.probe
        z,h,j=p.derivative(x)
        torch.testing.assert_close(z,p.net(x),atol=0,rtol=0)
        torch.testing.assert_close(j[:1],p.derivative(x[:1])[2],atol=1e-10,rtol=1e-10)
        v=torch.randn((2,D),dtype=x.dtype)
        step=1.e-8
        expected=(p.explicit(x,v*step)-p.explicit(x,-v*step))/(2*step)
        torch.testing.assert_close((j*v).sum((2,3)),expected,atol=1e-6,rtol=1e-6)

    def test_logits_and_ce(self):
        rng=np.random.default_rng(52)
        j=rng.normal(size=(6,10,12))
        z=rng.normal(size=(6,10))*2
        g,m,ce=views(z,j)
        y=torch.tensor(z,requires_grad=True)
        w=y.argmax(1)
        loss=nn.functional.cross_entropy(y,w,reduction="sum")
        direction=-torch.autograd.grad(loss,y)[0].numpy()
        a=np.einsum("ic,icd->id",direction,j)
        np.testing.assert_allclose(a,ce*direction.max(1)[:,None],atol=1e-12)
        for r in range(len(g)):
            i,k=np.argsort(-z[r])[:2]
            np.testing.assert_allclose(g[r],j[r,i]-j[r].mean(0))
            np.testing.assert_allclose(m[r],j[r,i]-j[r,k])
        np.testing.assert_allclose(views(z+1000,j)[2],ce,atol=1e-11)

    def test_head_projection(self):
        rng=np.random.default_rng(520)
        a=rng.normal(size=(50,8))
        z=rng.normal(size=(50,K["classes"]))
        y=np.arange(50)%K["classes"]
        params,info=fit_one(a,z,y,head=True)
        score=method_scores("head",params,z,a)
        expected=np.linalg.svd(a,full_matrices=False)[2][4:]
        np.testing.assert_allclose(score["head_flat"],((a@expected.T)**2).sum(1),rtol=1e-6)
        np.testing.assert_allclose(score["head_flat"].mean(),info["selected_energy"],rtol=1e-6)
        np.testing.assert_allclose(score["head_total"],score["head_flat"]+score["head_steep"],rtol=1e-6)


if __name__=="__main__":
    unittest.main()
