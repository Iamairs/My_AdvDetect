"""不依赖评测分数的几何、联合读法、划分和指标测试。"""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import base074 as base
import metrics074 as m
import scoring074 as sc
import calibrate074 as cal


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7401)

    def test_geometry(self):
        x = torch.rand(6, 1, 128, 128)
        x[0].zero_()
        x[1].fill_(1)
        net = base.op.BlindCentre().eval()
        torch.nn.init.normal_(net.net.end[-1].weight, std=0.01)
        y = base.op.mirror(x, net)
        # 逐块行列和不变，推理时固定一半小块。
        delta = F.pixel_unshuffle(y-x,2).reshape(len(x),2,2,64,64)
        self.assertLess(float(delta.sum(1).detach().abs().max()), 2e-6)
        self.assertLess(float(delta.sum(2).detach().abs().max()), 2e-6)
        self.assertTrue(torch.equal(y[:2],x[:2]))
        self.assertTrue(torch.equal(delta[:,:,:,::2,1::2],torch.zeros_like(delta[:,:,:,::2,1::2])))
        self.assertTrue(torch.allclose(base.op.mirror(y,net),x,atol=2e-6))
        self.assertGreater(float(delta.detach().abs().mean()),.005)

    def test_plateau(self):
        score = np.array([2.0]*95+[4.0]*5)
        self.assertEqual((score > m.same_cap(score)).sum(), 5)
        self.assertEqual(base.cutoff(score,.05),4.)
        self.assertEqual(m.auc(np.array([1., 2., 4.]),np.array([2., 2.])),.5)

    def test_split(self):
        d = base.data()
        h = base.normal_layout(d)
        self.assertEqual(len(set(h["scene"][h["fold"]!=0])),313)
        ix = base.b.split(d)
        self.assertFalse(set(ix["cal"]) & set(ix["normal"]))
        self.assertEqual(len(ix["normal"]),472)
        for train in base.S["folds"]:
            take = (h["fold"] == train)
            self.assertFalse(set(h["scene"][take]) & set(h["scene"][~take]))

    def test_heldout(self):
        q = {"limits":{k:{"fixed":{"x":i},"strict":{"x":-i}}
                        for i,k in enumerate(("pilot","1","2","source"))}}
        np.testing.assert_array_equal(m.thresholds(q,{},"x","fixed"),[0,2,1])
        np.testing.assert_array_equal(m.thresholds(q,{},"x","source_strict"),[-3,-3,-3])
        g={"normal":{"fold":np.array([1,2]),"x":np.array([2,2])}}
        np.testing.assert_array_equal(m.measure(g,q,"x","fixed")["normal"],[False,True])

    def test_joint(self):
        n = 512
        y = torch.arange(n)%10
        v = {"signed":torch.randn(n,512),"z":torch.randn(n,10)}
        for name in sc.PROBES:
            delta = torch.randn(n,512)
            v["delta_"+name] = delta
            v[name+"_response"] = delta.square().mean(1)
        st = sc.fit(v,y)
        out = sc.score(v,st)
        self.assertEqual(set(out),set(sc.COLUMNS))
        # 独立构造完整 521×521 矩阵并求解。
        q = v["z"].double() @ st["basis"]
        blocks = []
        for a in (q,v["delta_V"].double()):
            mu = torch.stack([a[y==i].mean(0) for i in range(10)])
            s = (a-mu[y]).square().sum().div((n-10)*a.shape[1]).sqrt()
            blocks.append(((a-mu[y])/s,(a-mu[v["z"].argmax(1)])/s))
        u, actual = (torch.cat([a[i] for a in blocks],1) for i in (0,1))
        c = u.T @ u / (n-10) + base.S["ridge"]*torch.eye(u.size(1), dtype=torch.double)
        expected = (actual*torch.linalg.solve(c,actual.T).T).sum(1)
        torch.testing.assert_close(out["V_joint"],expected,rtol=1e-9,atol=1e-9)
        torch.testing.assert_close(out["V_joint"],out["score_state"]+out["V_residual"])
        # 整体平移分类得分不影响去均值坐标。
        shifted = dict(v,z=v["z"].double()+100)
        torch.testing.assert_close(out["R_joint"],sc.score(shifted,st)["R_joint"])

    def test_floating_ids(self):
        a = {"ids":np.array([12,3,1,9])}
        np.testing.assert_array_equal(m.alignment(a,np.array([3,9,1])),[1,3,2])
        self.assertEqual(len(set(sc.COLUMNS)),37)


if __name__ == "__main__":
    unittest.main()
