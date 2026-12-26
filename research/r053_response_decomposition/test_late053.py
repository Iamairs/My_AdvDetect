"""Identities in the final blocks and matched-noise controls."""
import unittest

import numpy as np
import torch

from common053 import Probe
from late053 import Last, components, parts, contract, low
from matched053 import randomized, rms
from test_response052 import TinyResNet


class LateChecks(unittest.TestCase):
    def test_fixed_factors(self):
        torch.set_num_threads(2)
        torch.manual_seed(53)
        p=Probe(TinyResNet().double().eval().requires_grad_(False))
        x=torch.rand(3,1,64,64,dtype=torch.double)
        last=Last(p)
        z,u,d,aux=components(last,x)
        m,n=u.mean(0,keepdim=True),d.mean(0,keepdim=True)
        out=parts(u,d,m,n)
        raw,_,jac=p.derivative(x)
        torch.testing.assert_close(z,raw)
        torch.testing.assert_close(out["joint"],jac[:,:,0,-u.shape[1]:],rtol=1e-10,atol=1e-11)
        torch.testing.assert_close(out["forward"]+out["backward"]-contract(m,n)+out["interaction"],
                                   out["joint"],rtol=1e-10,atol=1e-11)
        for key in ("a_gate","b_gate"):
            self.assertTrue(((aux[key]>=0)&(aux[key]<=1)).all())
        self.assertFalse(any(m.relu._forward_pre_hooks for m in last.net.backbone.layer4))

    def test_least_energy(self):
        gram=np.diag([4.,1.,3.,2.])
        v,q=low(gram)
        np.testing.assert_allclose(v@v.T,np.diag([0.,1.,0.,1.]))
        self.assertAlmostEqual(q,.3)

    def test_noise_levels(self):
        rng=np.random.default_rng(90)
        x=rng.random((6,1,16,16),dtype=np.float32)
        d=(x+.1*rng.normal(size=x.shape)).clip(0,1).astype("f")-x
        d[0]=0
        for z in randomized(x,d,rng).values():
            self.assertTrue(z.min()>=0 and z.max()<=1)
            np.testing.assert_allclose(rms(z-x),rms(d),atol=1e-7)


if __name__=="__main__":
    unittest.main()
