"""Behavioral checks for source-only monotone IG weight learning."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'research/r028_layer_information'))
from auto_ig import learn, objective, validation_splits


class AutoIGTests(unittest.TestCase):
    options=dict(regularization=.01,pairwise_margin=1.,optimizer_tolerance=1e-7)

    def test_weight_moves_to_the_component_that_separates_attacks(self):
        normal=np.zeros((40,2))
        a=learn(normal,[np.tile([3.,0.],(30,1))],.05,.5,self.options)
        b=learn(normal,[np.tile([0.,3.],(30,1))],.05,.5,self.options)
        self.assertEqual(a['weight_I'],1.)
        self.assertEqual(b['weight_I'],0.)

    def test_equal_evidence_retains_prior(self):
        normal=np.zeros((40,2))
        result=learn(normal,[np.tile([2.,2.],(30,1))],.05,.72,self.options)
        self.assertAlmostEqual(result['weight_I'],.72,places=6)

    def test_repeating_one_budget_does_not_dominate_the_other(self):
        rng=np.random.default_rng(11)
        normal=rng.normal(size=(60,2))
        positives=[rng.normal([2,0],1,size=(20,2)),rng.normal([0,2],1,size=(30,2))]
        a=learn(normal,positives,.05,.5,self.options)
        b=learn(normal,[np.repeat(positives[0],5,axis=0),positives[1]],.05,.5,self.options)
        self.assertAlmostEqual(a['weight_I'],b['weight_I'],places=6)

    def test_risk_is_convex_and_numerically_finite(self):
        rng=np.random.default_rng(7)
        n=rng.normal(size=(60,2));p=[rng.normal([1,2],1,size=(30,2))]
        f=lambda w:objective(w,n,p,.05,.5,.01,1.)
        for left,right in rng.uniform(size=(40,2)):
            self.assertLessEqual(f((left+right)/2),.5*(f(left)+f(right))+1e-12)
        self.assertTrue(np.isfinite(objective(.5,n*10000,[p[0]*10000],.05,.5,.01,1.)))

    def test_weight_fit_and_threshold_calibration_scenes_are_disjoint(self):
        scenes=np.repeat(np.arange(60),3);labels=scenes%10
        options=dict(split_seeds=[4210],folds=3)
        seen=[]
        for _,_,fit,cal in validation_splits(labels,scenes,options):
            self.assertFalse(set(scenes[fit])&set(scenes[cal]))
            seen.extend(cal)
        self.assertEqual(sorted(seen),list(range(len(labels))))


if __name__=='__main__':unittest.main()
