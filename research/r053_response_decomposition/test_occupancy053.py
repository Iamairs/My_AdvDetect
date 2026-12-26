"""Minuscule count tables with independently computed conditional positive means."""
import unittest

import numpy as np
from occupancy053 import fit_counts,score,A


class OccupancyTests(unittest.TestCase):
    def test_count_conditioning(self):
        k=np.array([[0,1],[1,2],[2,2],[2,0]],np.uint8)
        h=np.array([[0.,3.],[.5,1.],[1.,2.],[3.,0.]])
        v=fit_counts(h,k,2,2)
        for c in range(2):
            u=h[:,c].sum()*2/k[:,c].sum()
            for i in range(3):
                z=k[:,c]==i
                ref=(2*h[z,c].sum()+2*u)/(k[z,c].sum()+2)*i/2
                self.assertAlmostEqual(v[i,c],ref)

    def test_constant_amplitudes(self):
        rng=np.random.default_rng(22)
        x=rng.integers(0,A["locations"]+1,size=(37,8))
        act=x*rng.random(8)/A["locations"]
        lut=fit_counts(act,x,A["locations"],16.)
        w=rng.normal(size=(10,8))
        z=act@w.T
        p=dict(lookup=lut,w=w,b=np.zeros(10),mu=np.zeros(8),sd=np.ones(8),
               coef=np.zeros((8,10)),zmean=np.zeros(10))
        d=score(dict(k=x,h=act,z=z),p)
        np.testing.assert_allclose(d["channel_diff"],0,atol=1.e-12)
        np.testing.assert_allclose(d["logit_diff"],0,atol=1.e-12)
        np.testing.assert_array_equal(d["observed"],d["estimated"])


if __name__=="__main__":
    unittest.main()
