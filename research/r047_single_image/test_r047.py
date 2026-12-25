"""Run with python -m unittest discover -s research/r047_single_image."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture047 import phase_control, q8
from evaluate047 import auc, cut, limits, matched
from methods import (S, directional, fit_linear, fit_period, margin_direction,
                     phase, single_scores, unit)


class Methods(unittest.TestCase):
    def test_exact_jvp(self):
        rng = torch.Generator().manual_seed(42)
        x = torch.randn((8, 1, 4, 4), generator=rng, dtype=torch.double, requires_grad=True)
        w = torch.randn((16, 9), generator=rng, dtype=torch.double)
        head = torch.randn((9, 4), generator=rng, dtype=torch.double)
        h = torch.tanh(x.flatten(1) @ w)
        z = h @ head
        y = torch.arange(8) % 4
        v, norm, alt = margin_direction(x, z, y)
        self.assertTrue((alt != y).all())
        for i in range(len(x)):
            self.assertEqual(z[i, alt[i]], max(z[i,j] for j in range(4) if j != y[i]))
        jvp = directional(x,h,dict(actual=v))["actual"]
        analytic = (1-h.square())*(v.flatten(1) @ w)
        torch.testing.assert_close(jvp,analytic)
        torch.testing.assert_close(((head.T[alt] - head.T[y]) * jvp).sum(1), norm)

    def test_zero_norm(self):
        v, norm = unit(torch.zeros((2,1,3,3)))
        self.assertEqual(v.abs().sum()+norm.sum(),0)

    def test_grouping_and_origin(self):
        x = np.random.default_rng(7).standard_normal((2,1,24,24))
        b = S["border"]
        for p in (2,4):
            a = phase(torch.as_tensor(x),p).numpy()
            d = []
            for axis in (-1,-2):
                z = np.diff(x[:,0], axis=axis)
                for k in S["lags"]:
                    e = z[:,b:24-b,b:24-b]
                    f = z[:,b:24-b,b+k:24-b+k] if axis==-1 else z[:,b+k:24-b+k,b:24-b]
                    v = np.stack([(e*f)[:,i::p,j::p].mean((1,2)) for i in range(p) for j in range(p)],1)
                    d.append(v-v.mean(1,keepdims=True))
            np.testing.assert_allclose(a,np.stack(d,1),rtol=1e-11,atol=1e-12)

    def test_spectral_control(self):
        rng = torch.Generator().manual_seed(12)
        delta = torch.randn(5,1,32,32,generator=rng,dtype=torch.double)/200
        clean = torch.full_like(delta,.5)
        y = phase_control(delta,clean,rng)-clean
        torch.testing.assert_close(torch.fft.fft2(y).abs(),torch.fft.fft2(delta).abs())
        self.assertFalse(torch.allclose(delta,y))

    def test_projection_and_mahalanobis(self):
        rng = np.random.default_rng(32)
        n,d = 160,24
        a = dict(h=rng.normal(size=(n,d)), z=rng.normal(size=(n,3)),
                 slope=rng.normal(size=(n,d)), finite_gap=rng.normal(size=(n,d)),
                 energy=np.ones(n), hf_fraction=np.ones(n))
        for k,p in (("p2",2),("p4",4)):
            for prefix in ("","grad_"):
                a[prefix+k] = rng.normal(size=(n,6,p*p))
        params = {**fit_linear(a,np.arange(n)%3),**fit_period(a)}
        s = single_scores(a,params)
        x = (a["h"]-params["mu"])/params["sd"]
        np.testing.assert_allclose(params["cross"].T @ params["weights"][:,0],0,atol=1e-10)
        self.assertGreater((a["slope"]/params["sd"] @ params["weights"][:,0]).mean(),0)
        self.assertAlmostEqual(s["derivative"].std(ddof=1),1)
        diff = x[:,None,:]-params["means"]
        ref = np.einsum("bci,ij,bcj->bc",diff,params["precision"],diff)
        np.testing.assert_allclose(s["maha"],ref.min(1),rtol=1e-11)
        orig = ((a["p2"]-params["center_p2"]) * params["template_p2"]).sum((1,2))
        np.testing.assert_allclose(s["period"],orig)
        np.testing.assert_allclose(s["permutations"][:,0],orig)

    def test_threshold_and_ranking(self):
        z = np.arange(300)
        folds = z//100
        np.testing.assert_equal(limits(z,folds),[195,295,95])
        self.assertEqual(cut(z[:100],False),94)
        self.assertAlmostEqual(auc([2,3],[1,2]),.875)
        self.assertEqual(auc([1],[1]),.5)
        self.assertFalse((np.ones(100)>cut(np.ones(100))).any())
        a = np.arange(256,dtype=np.float32)/255
        np.testing.assert_array_equal(q8(a),a)

    def test_matching(self):
        base = dict(pred=np.array([1,2,1,1]),label=np.array([0,0,1,0]),
                    fold=np.zeros(4),scene=np.arange(4),msp=np.full(4,.2),margin=np.full(4,-1.))
        other = dict(pred=np.array([1,1,2]),scene=np.array([0,1,1]),fold=np.zeros(3),
                     msp=np.array([.2,.24,.2]),margin=np.full(3,-1.),success=np.ones(3,bool))
        i,j = matched(other,base)
        np.testing.assert_equal(i,[0])
        np.testing.assert_equal(j,[3])


if __name__=="__main__":
    unittest.main()
