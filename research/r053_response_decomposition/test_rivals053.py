import unittest
import numpy as np
from rivals053 import relative,raw_score


class RivalsTests(unittest.TestCase):
    def test_best_other(self):
        a=np.array([[.7,.2,.3],[2.,6.,3.],[5.,3.,5.],[1.,1.,2.]])
        p=np.array([1,1,0,1])
        x=relative(a,p)
        np.testing.assert_allclose(x,[2/3,3,5/3,1])
        np.testing.assert_allclose(x,relative(a*np.arange(1,5)[:,None],p))

    def test_raw_score(self):
        r=np.random.default_rng(537)
        j=r.normal(size=(12,10,9))
        y=np.arange(len(j))%2
        bases=[np.eye(9)[:,i:i+4] for i in [0,4]]
        val=raw_score(j,y,bases)
        direct=[np.sum(j[i,:,4*k:4*k+4]**2)/np.sum(j[i]**2) for i,k in enumerate(y)]
        np.testing.assert_allclose(val,direct)


if __name__=="__main__":
    unittest.main()
