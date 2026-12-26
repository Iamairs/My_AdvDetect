import unittest

import numpy as np
from scipy.linalg import helmert

from angles053 import spectrum
from contrast053 import gram


class Angles(unittest.TestCase):
    def test_principal_values(self):
        rng=np.random.default_rng(533)
        j=rng.normal(size=(8,10,50))
        _,s,_,_=spectrum(gram(j),gram(j[:,:,:25]),gram(j[:,:,25:]))
        # QR spans logit contrasts directly in the full parameter space.
        q,_=np.linalg.qr((helmert(10)@j).transpose(0,2,1))
        proof=np.linalg.svd(q[:,:25],compute_uv=False)**2
        np.testing.assert_allclose(s,proof[:,::-1],atol=1.e-12)
        jj=7*j[:,rng.permutation(10)]+j[:,0:1]
        _,v,_,_=spectrum(gram(jj),gram(jj[:,:,:25]),gram(jj[:,:,25:]))
        np.testing.assert_allclose(s,v,atol=1.e-12)

    def test_degeneracy(self):
        a=np.zeros((1,10,10))
        a[:,0,0]=1
        with self.assertRaises(ValueError):
            spectrum(a,a,a)


if __name__=="__main__":
    unittest.main()
