"""小规模人工数据复算逐条件计数及场景抽样，禁止用检测响应选样。"""
import unittest
import numpy as np

import intervals074 as boot
import metrics074 as m
import analyze074 as an
import matched074 as both
import explain074 as reason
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

    def test_normal_noise_pairing(self):
        normal=dict(ids=np.array([1,4,7,9]),fold=np.array([1,1,2,2]),pred=np.array([1,0,0,3]),
                    label=np.array([0,0,0,3]),k=np.array([0.,4.,2.,5.]))
        after=m.subset(normal,[3,1,0,2])
        after["k"]=np.array([2.,4.,3.,6.])
        pos=m.subset(normal,[1,3])
        pos["k"]=np.array([3.,6.])
        q={"limits":{part:{"fixed":{"k":3.}} for part in ["pilot","1","2"]}}
        g={"normal":normal,m.TAGS[0]:pos,"noise_8":after}
        h,d,c=m.metrics("vgg19","confirm",g,q,names=["k"],rules=["fixed"])
        self.assertAlmostEqual(d[0]["vs_uniform"],5/8)
        paired=next(r for r in c if r["subset"]=="correct_both")
        self.assertEqual([paired[k] for k in ("n","alarm","before","emerged","cleared")],[3,2,2,1,1])

    def test_remained_wrong(self):
        baseline={k+"_joint":np.arange(20) for k in m.PROBES}
        pos={"pred":np.array([1,2,3,4]),"label":np.array([0,0,0,0]),"fold":np.ones(4,int)}
        for k in m.PROBES:
            pos[k+"_after"]=np.array([0,2,1,0])
            pos[k+"_joint"]=np.array([19.,20.,21.,16.])
        spec={k+"_joint":20. for k in m.PROBES}
        q={"limits":{part:{"fixed":spec} for part in ("pilot","1","2")}}
        rows=an.post_reflection("resnet18",{"normal":baseline,"cw":pos},q)
        for r in rows:
            self.assertEqual((r["n"],r["still_wrong"],r["unchanged"]),(4,2,1))
            self.assertEqual((r["hit"],r["still_hit"],r["unchanged_hit"]),
                             (1,1,0) if r["rule"]=="fixed" else (3,2,1))

    def test_signed_components(self):
        delta=np.array([[3.,0.],[0.,2.],[1.,3.]])
        mu=np.array([[1.,0.],[0.,0.]])
        precision=np.diag([.2,2.])
        a,b=reason.factor(delta,np.array([1,1,0]),np.array([1.8,8.,18.]),mu,1.,precision)
        np.testing.assert_allclose(a,[9.,4.,9.])
        np.testing.assert_allclose(b,[.2,2.,2.])
        obs=reason.centre_shift(delta,mu,np.array([1,1,0]),np.array([0,1,1]))
        self.assertEqual(obs["centre_larger"],1)
        self.assertEqual(obs["centre_switches"],2)
        self.assertAlmostEqual(obs["centre_geometric_ratio"],(9/4*9/10)**(1/3))
        with self.assertRaises(AssertionError):
            reason.factor(delta,np.array([1,1,0]),np.array([1.8,7.,18.]),mu,1.,precision)

    def test_confidence(self):
        z = np.zeros((3,10))
        z[0,0]=1000
        z[1,2]=2
        np.testing.assert_array_equal(an.high_confidence(z),[True,False,False])

    def test_identical_inputs(self):
        n=100
        ix=np.arange(n)
        a={"ids":ix,"scene":ix,"label":np.zeros(n,int),"pred":np.zeros(n,int),
           "fold":1+(ix>=n//2).astype(int)}
        for p in m.PROBES:
            a[p+"_move"]=ix/200
        for mth in both.READOUTS:
            a[mth]=ix/100
        panels={}
        for t in m.TARGETS:
            panels[t]={"normal":a}
            take=np.arange(0,n-5) if t=="vgg19" else np.arange(n-1,5,-1)
            for src in both.SOURCES:
                for k in m.XFER:
                    q=m.subset(a,take)
                    q["pred"][:]=2
                    for kind in S["primary"]:
                        q[m.alias(t)[0]+"_"+kind][:]=1.5
                        q[m.alias(t)[1]+"_"+kind][:]=0.0
                    q["P_joint"][:]=1.5 if t=="vgg19" else 0.
                    panels[t][k if t==src else src+"__"+k]=q
        keep=both.align(panels)
        d,h,readers=both.paired(keep,20)
        self.assertEqual(len(d),2*7*3*6*2)
        self.assertEqual(len(readers),3*7*2)
        for r in readers:
            sign=1 if r["method"][0] in "VP" else -1 if r["method"][0]=="R" else 0
            self.assertEqual(r["v_minus_r"],sign)
            self.assertEqual(r["lower"],r["upper"])
            self.assertEqual(r["draws"],20)
        self.assertEqual(len(h),3*3*2*2)
        self.assertTrue(all(r["n"]==89 for r in d))
        for r in h:
            self.assertEqual(r["difference"],2 if r["target"]=="interaction" else 1)
            self.assertEqual(r["lower"],r["upper"])
            self.assertEqual(r["unique_base_ids"],89)
        panels["vgg19"][m.XFER[0]]["R_move"][10]+=1.
        with self.assertRaises(AssertionError):
            both.align(panels)

    def test_geometry_both_seeds(self):
        g={"dist_"+k:np.array([v,.1]) for k,v in
           zip(["R_V","R2_V2","R_R2","V_V2","R_P","V_P"],[1,2,.4,.7,.5,.6])}
        g.update({"cos_"+k[5:]:1-v/3 for k,v in g.items()})
        self.assertTrue(all(r["cross_both_more_different"]==1 for r in both.geometry(g)))


if __name__=="__main__":
    unittest.main()
