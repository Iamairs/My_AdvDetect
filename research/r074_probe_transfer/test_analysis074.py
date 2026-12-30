"""小规模人工数据复算逐条件计数及场景抽样，禁止用检测响应选样。"""
import unittest
import numpy as np

import intervals074 as boot
import metrics074 as m
import analyze074 as an
from base074 import S, cutoff


class AnalysisTest(unittest.TestCase):
    def test_reweight(self):
        rng = np.random.default_rng(742)
        counts = rng.integers(1,10,60)
        scene = np.repeat(np.arange(len(counts)),counts)
        fold = 1+(scene>=30).astype(int)
        score = rng.integers(0,600,len(scene))/600
        val = {"scene":scene, "fold":fold, "score":score}
        weights, index = boot.draws(val,2,50)
        keys = np.array([index[k] for k in scene])
        self.assertEqual(len(set(index.values())),60)
        matched = boot.limits(score,keys,weights,True)
        cuts = {}
        for f in (1,2):
            train = fold!=f
            cuts[f] = (boot.limits(score[train],keys[train],weights), matched)
        rate = boot.rates(val,keys,weights,"score",cuts)
        for j in range(51):
            idx = np.repeat(np.arange(len(scene)),weights[keys,j])
            same = m.same_cap(score[idx])
            self.assertEqual(matched[j],same)
            hits = 0
            for f in (1,2):
                other = idx[fold[idx]!=f]
                test = idx[fold[idx]==f]
                q = cutoff(score[other],S["main_alpha"])
                self.assertEqual(cuts[f][0][j],q)
                hits += (score[test]>q).sum()
            self.assertAlmostEqual(rate[0,j],hits/len(idx))
            self.assertAlmostEqual(rate[1,j],np.mean(score[idx]>same))

    def test_inputs_and_predicate(self):
        normal = dict(ids=np.array([1,4,7,9]),fold=np.array([1,1,2,2]),pred=np.array([1,0,0,3]),
                      label=np.array([0,0,0,3]),k=np.arange(4,dtype=float))
        pos = dict(ids=np.array([9,4]),fold=np.array([2,1]),pred=np.array([0,1]),label=np.array([3,0]),
                   k=np.array([1.5,3.]))
        g = {"normal":normal, m.TAGS[0]:pos}
        q = {"limits":{part:{"fixed":{"k":v}} for part,v in [("pilot",5.),("1",1.),("2",3.)]}}
        h,d,c = m.metrics("vgg19","confirm",g,q,names=["k"],rules=["fixed"])
        self.assertEqual((h[0]["normal_fp"],d[0]["hit"],d[0]["base_fp"],d[0]["new_hit"]),(2,1,1,0))
        self.assertEqual(c[1]["n"],1)
        self.assertAlmostEqual(d[0]["auc"],(2+3.5)/8)
        self.assertEqual(an.paired_counts(np.array([True,False]),np.array([True,True]),np.ones(2,bool)),
                         dict(n=2,both=1,own_only=0,swapped_only=1,neither=0))

    def test_confidence(self):
        z = np.zeros((3,10))
        z[0,0]=1000
        z[1,2]=2
        np.testing.assert_array_equal(an.high_confidence(z),[True,False,False])


if __name__=="__main__":
    unittest.main()
