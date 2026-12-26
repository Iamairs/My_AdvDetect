import unittest
import numpy as np

from disagreement053 import match_count
from validation053 import splits
from error_report053 import sub, limits, RULE, KEYS, val
from hard053 import weights_and_bounds, pair_values, B
from common053 import TAGS


class ErrorChecks(unittest.TestCase):
    def test_exact_budget_uses_strict_threshold(self):
        samples=np.array([5.,3.,4.,2.,1.])
        t=match_count(samples,2)
        self.assertEqual(t,3.)
        np.testing.assert_array_equal(samples>t,[1,0,1,0,0])
        with self.assertRaises(ValueError):
            match_count(np.array([1.,2.,2.,3.]),2)

    def test_historical_cases_partitions(self):
        historical=np.array([True,True,True,False])
        a=dict(success=historical,still=np.array([True,True,False,False]),
               common=np.array([True,False,False,False]),restored=np.array([False,True,False,False]))
        for fn in (sub,splits):
            out=fn(TAGS[-1],a)
            np.testing.assert_array_equal(out["historical"],historical)
            np.testing.assert_array_equal(out["common"]|out["restored"],out["still"])
            self.assertFalse((out["common"]&out["restored"]).any())
            self.assertEqual(out["still"].sum(),2)

    def test_normal_errors_are_counted(self):
        a=dict(label=np.array([1,2,3,4]),pred=np.array([1,3,3,1]))
        for fn in (sub,splits):
            out=fn("normal",a)
            self.assertEqual(out["all"].sum(),4)
            np.testing.assert_array_equal(out["wrong"],[0,1,0,1])
            np.testing.assert_array_equal(out["correct"],[1,0,1,0])

    def test_disagreement_does_not_move_to_next_order_statistic(self):
        scores=np.linspace(.5,.95,801)
        x=np.r_[scores,1+np.arange(1,val.N+1)*.01]
        source={k:x for k in KEYS}
        rules={(mode,k):t for mode,k,t in limits(source)}
        self.assertEqual(rules["same_count",RULE],1.)
        self.assertEqual(rules["same_count_order",RULE],.95)
        self.assertEqual(rules["different_class",RULE],1.)

    def test_joint_scene_resampling(self):
        p=np.array([1.,2.,3.])
        q=np.array([1.,.5])
        source=np.array([0,1,1])
        neg=np.array([0,1])
        mask=np.array([[True,True],[False,True],[True,False]])
        w=np.array([[1,1],[2,0],[0,2]])
        size,lo,hi=weights_and_bounds(pair_values(p,q),mask,source,neg,w)
        self.assertEqual(size,3)
        numbers=[]
        for x in w:
            a=np.repeat(np.arange(3),x[source])
            b=np.repeat(np.arange(2),x[neg])
            numbers.append(np.mean([float(p[i]>q[j])+.5*float(p[i]==q[j])
                                    for i in a for j in b if mask[i,j]]))
        np.testing.assert_allclose([lo,hi],np.quantile(numbers,B["bounds"]))


if __name__=="__main__":
    unittest.main()
