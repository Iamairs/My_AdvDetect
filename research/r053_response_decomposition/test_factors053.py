"""CPU-only identities for hooks, counterfactual factors and the logarithmic split."""
import unittest

import numpy as np
import torch

from common053 import Probe, K
from test_response052 import TinyResNet
from factors053 import factored, dissect, measure, layer_log_change


class FactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5301)
        torch.set_num_threads(2)
        cls.p=Probe(TinyResNet().double().eval().requires_grad_(False))
        cls.x=torch.rand(2,1,32,32,dtype=torch.double)
        cls.y=cls.x*.63+.2

    def test_ends_match_parameter_derivatives(self):
        z,j,n=factored(self.p,[self.x,self.y])
        for i,img in enumerate((self.x,self.y)):
            raw,_,jac=self.p.derivative(img)
            torch.testing.assert_close(z[i],raw)
            torch.testing.assert_close(j[i,i],jac[:,:,0],atol=1e-11,rtol=1e-11)
        self.assertTrue((n>=0).all())
        self.assertFalse(any(m._forward_hooks for m in self.p.layers))

    def test_cross_uses_the_right_input(self):
        p=self.p
        z,j,n=factored(p,[self.x,self.y])
        # Check a cross term by inserting the other image's convolution change as a constant.
        which=2
        mod=p.layers[which]
        x=[]
        h=mod.register_forward_pre_hook(lambda layer,inp:x.append(inp[0].detach()))
        try:
            p.net(self.x)
        finally:
            h.remove()
        b=torch.nn.functional.conv2d(x[0],p.basis[which],padding=mod.padding,stride=mod.stride)
        w=torch.randn(len(b),b.shape[1],1,1,dtype=b.dtype)
        def direct(step):
            hh=mod.register_forward_hook(lambda layer,inp,out:out+step*w*b)
            try:
                return p.net(self.y)
            finally:
                hh.remove()
        fd=(direct(1.e-7)-direct(-1.e-7))/2.e-7
        lo,hi=p.cut[which:which+2]
        expected=(j[0,1,:,:,lo:hi]*w.flatten(1)[:,None]).sum(-1)
        torch.testing.assert_close(fd,expected,rtol=1.e-5,atol=1.e-7)

    def test_split_reversal_and_same_image(self):
        rng=np.random.default_rng(53)
        j=rng.normal(size=(2,2,7,10,12))
        v=np.linalg.qr(rng.normal(size=(12,6)))[0]
        a=dissect(j,v,[3,5,4])
        b=dissect(j[::-1,::-1],v,[3,5,4])
        for k in ("delta","forward","downstream"):
            np.testing.assert_allclose(a["layer_"+k],-b["layer_"+k],atol=1e-12)
        c=dissect(np.broadcast_to(j[0,0],j.shape),v,[3,5,4])
        np.testing.assert_allclose(c["layer_delta"],0,atol=1.e-12)
        np.testing.assert_allclose(layer_log_change(j[0,0],3*j[0,0],v,[3,5,4]),0,atol=1e-12)
        np.testing.assert_allclose(measure(j[0,0],v)["share"],a["share"][0,0])


if __name__=="__main__":
    unittest.main()
