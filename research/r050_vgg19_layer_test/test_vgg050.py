"""Independent algebra, reference-layer, leakage and repeated-scene checks."""
import sys
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
from base050 import Q, MAIN
from capture050 import score, fit, distance, taps
from spatial050 import dual_fit, dual_score
from evaluate048 import threshold_map
from paired050 import subset
from uncertainty048 import draw_thresholds, counts


class Checks(unittest.TestCase):
    def test_three_forms_of_distance(self):
        rng = np.random.default_rng(501)
        for n,p in [(28,51),(53,11)]:
            x = rng.normal(size=(n,p))
            y = np.arange(n)%3
            x[:,0] = 0.
            x[:,1] = x[:,2]
            t = rng.normal(size=(13,p))
            classes = rng.integers(0,3,len(t))
            sd = np.maximum(x.std(0,ddof=1),Q["floor"])
            sd[0] = 1.
            z = x/sd
            means = np.array([z[y==k].mean(0) for k in np.unique(y)])
            r = z-means[y]
            prec = np.linalg.inv(r.T@r/(n-3)+Q["ridge"]*np.eye(p))
            v = t[:,None]/sd-means
            full = np.einsum("nki,ij,nkj->nk",v,prec,v)
            direct = full[np.arange(len(t)),classes]
            d, near = distance(t,classes,fit(x,y))
            np.testing.assert_allclose(d,direct,rtol=1e-10)
            np.testing.assert_allclose(near,full.min(1),rtol=1e-10)
            np.testing.assert_allclose(dual_score(t,classes,dual_fit(x,y)),direct,rtol=1e-10)

    def test_inplace_activation(self):
        net = nn.Module()
        net.backbone = nn.Module()
        net.backbone.features = nn.Sequential(*[nn.Identity() for _ in range(35)],nn.ReLU(True))
        net.backbone.classifier = nn.Sequential(*[nn.Identity() for _ in range(5)])
        x = torch.linspace(-2.,2.,512*8*8).reshape(1,512,8,8)
        with taps(net) as observed:
            net.backbone.features(x.clone())
            net.backbone.classifier(torch.ones(1,4096))
            torch.testing.assert_close(observed["pre54"],x.mean((2,3)))
            torch.testing.assert_close(observed["relu54"],x.relu().mean((2,3)))
        self.assertTrue(all(not m._forward_hooks for m in net.modules()))

    def test_disjoint_calibration(self):
        folds = np.repeat([0,1,2],100)
        a = dict(fold=folds,scene=np.arange(len(folds)),v=np.arange(len(folds)))
        t = threshold_map(a,"v",MAIN,.05)
        self.assertTrue(np.isnan(t[0]))
        self.assertEqual(t[1],295)
        self.assertEqual(t[2],195)
        a["scene"][-1] = 101
        with self.assertRaises(ValueError):
            threshold_map(a,"v",MAIN,.05)

    def test_intersection(self):
        a = dict(label=np.array([1,2,3,4]),fold=np.array([0,1,2,2]),scene=np.arange(4),
                 ids=np.arange(4),success=np.array([True,False,True,True]),msp=np.array([0.,0.,.2,.001]))
        b = dict(a,success=np.array([True,True,False,True]))
        np.testing.assert_array_equal(subset(a,"cw",common={"cw":b}),[False,False,False,True])
        np.testing.assert_array_equal(subset(a,"cw",high=True),[False,False,False,True])
        b["ids"] = b["ids"][::-1]
        with self.assertRaises(ValueError):
            subset(a,"cw",common={"cw":b})

    def test_scene_draw(self):
        rng = np.random.default_rng(502)
        idx = np.arange(150)%7
        z = rng.integers(0,25,len(idx))
        w = rng.multinomial(7,np.full(7,1/7),size=20)
        thresholds = draw_thresholds(z,idx,w,.05)
        hit,n = counts(z,idx,w,thresholds)
        for i,u in enumerate(w):
            r = np.sort(np.repeat(z,u[idx]))
            cut = r[int(np.ceil(.95*(len(r)+1)))-1]
            self.assertEqual((cut,(r>cut).sum(),len(r)),(thresholds[i],hit[i],n[i]))


if __name__ == "__main__":
    unittest.main()
