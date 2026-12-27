"""Checks independent of the local classifier and image archive."""
from pathlib import Path
import unittest

import numpy as np
import yaml
from pairs061 import match, noise, cells, rms, contrast, win

D = yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text(encoding="utf-8"))["data"]


class Controls(unittest.TestCase):
    def test_cells(self):
        x = np.array([[0,.3,.9,.2],[.4,.1,.4,.5]], dtype="f")[:,None,None,:]
        y = np.array([[0,.5,1,.3],[.1,.2,.8,.7]], dtype="f")[:,None,None,:]
        p = np.array([[0,1]])
        q, info = cells(x,y,p,False)
        np.testing.assert_array_equal(q[0,:2],y)
        np.testing.assert_allclose(q[0,:,0,0,1],[.5,.2,.4,.3],atol=1e-7)
        self.assertEqual(info["inside"][0], .5)
        m, strict = cells(x,y,p,True)
        np.testing.assert_array_equal(m[0,:,:,:,::2],x[[0,1,0,1],:,:,::2])
        np.testing.assert_array_equal(m[...,1::2],q[...,1::2])
        used = m[0]-x[[0,1,0,1]]
        np.testing.assert_allclose(used[:2],used[[3,2]],atol=1e-7)
        self.assertTrue(np.all(strict["energy"]<1))

    def test_cancellation(self):
        a = np.array([[12,26,16,22],[1,3,3,1],[5,4,1,2],[1,1,3,4]])
        np.testing.assert_array_equal(contrast(a), [0,0,6,-5])
        np.testing.assert_array_equal(win(a), [.5,.5,1,0])

    def test_match(self):
        a = np.array([0,0,0,1,1,1,1])
        p = match(a,np.array([.1,.11,.6,.2,.3,.1,.4]),np.ones(7),D)
        self.assertEqual(len(np.unique(p)),6)
        self.assertNotIn(2,p)
        np.testing.assert_array_equal(a[p[:,0]],a[p[:,1]])

    def test_noise(self):
        rng = np.random.default_rng(186)
        x = rng.uniform(.02,.99,(5,1,8,8)).astype("f")
        x[...,0,:] = 0
        target = np.linspace(.003,.015,len(x))
        for key in D["noise"]:
            a = noise(x,target,key,rng,D)
            np.testing.assert_allclose(rms(a-x),target,rtol=0,atol=D["noise_atol"])
            self.assertTrue((a>=0).all() and (a<=1).all())


if __name__ == "__main__":
    unittest.main()
