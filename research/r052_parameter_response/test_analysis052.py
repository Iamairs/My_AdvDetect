"""Synthetic checks for ablations, calibration, weighting and paired diagnostics."""
import unittest

import numpy as np

from audit052 import threshold, binary
from coverage052 import positions, join
from report052 import scene_mean
from diagnose052 import compare
from evaluate052 import cut, K
from repeat052 import controls


class Checks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(45)
        self.j=rng.normal(size=(5,10,8))
        self.z=rng.normal(size=(5,10))
        self.v=np.linalg.qr(rng.normal(size=(8,8)))[0]
        self.fit=dict(basis=self.v,perm=rng.permutation(8),diag=rng.permutation(8))
        self.args=([3,5],)

    def test_energy_and_cross_terms(self):
        v=self.v[:,:int(8*K["quiet_fraction"])]
        p=v@v.T
        obs=controls(self.j,self.z,self.fit,*self.args)
        for i,j in enumerate(self.j):
            denom=np.trace(j@j.T)
            self.assertAlmostEqual(np.trace(j@p@j.T)/denom,obs["kernel_all_share"][i])
            self.assertAlmostEqual(np.trace(j@np.diag(p.diagonal())@j.T)/denom,obs["diagonal"][i])
            x=np.trace(j[:,:3]@j[:,:3].T)*np.trace(p[:3,:3])/3
            y=np.trace(j[:,3:]@j[:,3:].T)*np.trace(p[3:,3:])/5
            self.assertAlmostEqual((x+y)/denom,obs["layer_only"][i])
            c=j-j.mean(0)
            self.assertAlmostEqual(np.trace(c@p@c.T)/np.trace(c@c.T),obs["centered"][i])

    def test_uniform_shift_rescaling_and_rotation(self):
        raw=controls(self.j,self.z,self.fit,*self.args)
        alt=controls(self.j*3,self.z,self.fit,*self.args)
        shifted=controls(self.j+self.j[:,:1],self.z,self.fit,*self.args)
        np.testing.assert_allclose(raw["centered"],shifted["centered"])
        rot=dict(self.fit)
        rot["basis"]=self.v[:,[3,0,1,2,4,5,6,7]]
        perm=controls(self.j,self.z,rot,*self.args)
        for key in raw:
            np.testing.assert_allclose(perm[key],raw[key])
            np.testing.assert_allclose(alt[key],raw[key]*(9 if key=="kernel_flat" else 1))

    def test_decompose(self):
        a=dict(kernel_all_flat=np.array([2.,8.]),kernel_all_total=np.array([20.,20.]),
               kernel_all_share=np.array([.1,.4]))
        b=dict(kernel_all_flat=np.ones(2),kernel_all_total=np.array([10.,10.]),
               kernel_all_share=np.array([.1,.1]))
        res=compare(a,b)
        self.assertAlmostEqual(res["numerator"],4.)
        self.assertAlmostEqual(res["denominator"],2.)
        self.assertAlmostEqual(res["fraction"],2.)

    def test_thresholds_and_ties(self):
        cal=np.arange(811,dtype=float)
        for alpha,expected in ((.05,771),(.01,803)):
            self.assertEqual(cut(cal,alpha),expected)
            self.assertEqual(threshold(cal,alpha),expected)
        controls=np.repeat(np.arange(10),15)
        pos=np.array([8,9,10])
        self.assertEqual(cut(controls,.05,False),9)
        self.assertAlmostEqual(binary(pos,controls)[1],1/3)
        self.assertAlmostEqual(binary(np.ones(10),np.ones(20))[0],.5)

    def test_reuse_scores_by_id(self):
        ids=np.array([41,2,55,1,90])
        ix=positions(ids,[90,2])
        old={"pred":np.array([8,1]),"value":np.array([.8,.1])}
        fresh={"pred":np.array([0,2,3]),"value":np.array([.0,.2,.3])}
        out=join(ix,old,fresh)
        np.testing.assert_array_equal(out["pred"],[0,1,2,3,8])
        np.testing.assert_array_equal(out["sampled"],[False,True,False,False,True])
        np.testing.assert_allclose(out["value"],out["pred"]*.1)

    def test_scene_balance(self):
        flag=np.array([True,True,True,False,False])
        scenes=np.array(["b","b","b","b","a"])
        self.assertAlmostEqual(scene_mean(flag,scenes),.375)
        self.assertTrue(np.isnan(scene_mean(flag[:0],scenes[:0])))


if __name__=="__main__":
    unittest.main()
