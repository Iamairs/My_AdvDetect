"""Denominators, paired resampling, and near-tie controls on small, exact examples."""
import unittest
import numpy as np

from report053 import alarms, stats, union_draws, retained, BASE, positions
from diagnose053 import comparison, win


class ReportChecks(unittest.TestCase):
    def test_strict_thresholds_and_union(self):
        a={BASE:np.array([.8,.9,.4,.8]),"gap":np.array([-.6,-.7,-.1,-.4])}
        h,q=alarms(a,"small",(.8,-.4))
        self.assertIsNone(q)
        np.testing.assert_array_equal(h,[False,True,True,False])
        self.assertAlmostEqual(win(.5,.5),.5)

    def test_counts_by_scene(self):
        a=np.array(["x","x","y","z"])
        h=np.array([1,1,0,0],bool)
        x=stats(a,np.array([1,1,1,0],bool),(h,None))
        self.assertEqual(x["n"],3)
        self.assertAlmostEqual(x["rate"],2/3)
        self.assertAlmostEqual(x["scene_rate"],.5)
        self.assertTrue(np.isnan(x["rate1"]))

    def test_draws_against_expansion(self):
        rng=np.random.default_rng(530221)
        a={BASE:rng.normal(size=13),"gap":-rng.uniform(size=13)}
        mask=np.arange(13)%3!=1
        idx=rng.integers(0,5,size=mask.sum())
        w=rng.multinomial(5,np.full(5,.2),size=225)
        t,q=rng.normal(size=len(w)),-rng.uniform(size=len(w))
        h,n=union_draws(a,idx,w,mask,(t,q))
        for i in range(len(w)):
            members=np.repeat(np.flatnonzero(mask),w[i,idx])
            self.assertEqual(n[i],len(members))
            self.assertEqual(h[i],sum((a[BASE][members]>t[i])|(a["gap"][members]>q[i])))

    def test_success_alignment(self):
        n=dict(ids=np.array([15,10,14,16,13]),pred=np.array([4,8,1,0,2]))
        a=dict(ids=np.array([14,15,10,13]),pred=np.array([8,4,4,3]),label=np.array([1,4,9,2]),
               success=np.array([True,True,True,False]))
        ix=positions(n["ids"],a["ids"])
        np.testing.assert_array_equal(retained(n,a,ix),[True,False,False,False])

    def test_matching_excludes_scenes_and_handles_ties(self):
        x=dict(gap=np.array([0.,-.01]),scene=np.array(["a","b"]),pred=np.array([2,2]))
        y=dict(gap=np.array([0.,-.0109,-.005,-.01,-.01]),scene=np.array(["c","c","c","b","c"]),
               pred=np.array([2,2,2,2,3]))
        _,_,m=comparison(x,y)
        np.testing.assert_array_equal(m["tight"],[[1,0,0,0,0],[0,1,0,0,0]])
        self.assertTrue(m["absolute"][1,2])


if __name__=="__main__":
    unittest.main()
