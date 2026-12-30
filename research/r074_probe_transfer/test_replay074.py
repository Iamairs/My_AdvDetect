"""接口与独立读数复核。只用人工张量，不打开评测图。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import base074 as base
import scoring074 as sc
import amplitude074 as amp
import evaluate074 as ev
import numeric074 as ref
from device_check074 import compare_ranks
from single074 import conditional


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_chunked_resume(self):
        def observe(x, *_):
            return {"x":torch.as_tensor(x),"y":torch.as_tensor(x[:,0]*2)}
        class Pace:
            maximum=0
            rest=0.
        x=np.random.default_rng(12).uniform(size=(600,16)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            with patch.object(ev,"DEST", Path(d)), patch.object(ev,"capture",side_effect=observe) as fn:
                args=(x,None,None,Pace(),"vgg19","synthetic","unit-test")
                a=ev.checkpointed(*args)
                b=ev.checkpointed(*args)
                np.testing.assert_array_equal(a["x"].numpy(),x)
                torch.testing.assert_close(a["y"],b["y"])
                self.assertEqual(fn.call_count,3)
                x[0,0]+=1
                with self.assertRaises(ValueError):
                    ev.checkpointed(*args)

    def test_gpu_rank_reference(self):
        before=np.arange(20,dtype=float)
        after=before.copy()
        after[18]=18.5
        r=compare_ranks(np.array([18.,18.25,18.5,19.]),before,after)
        self.assertEqual((r["old_fp"],r["new_fp"]),(1,1))
        self.assertEqual((r["old_hit"],r["new_hit"],r["changed"]),(3,1,2))
        self.assertAlmostEqual(r["old_auc"]-r["new_auc"],2/80)
        tied=compare_ranks(np.array([7.]),np.ones(21)*7,np.ones(21)*7)
        self.assertEqual(tied["old_fp"],0)
        self.assertEqual(tied["old_auc"],.5)

    def test_norm_matching(self):
        torch.manual_seed(73)
        x=torch.rand((8,1,128,128))
        d=torch.rand_like(x)-x
        shift=torch.rand_like(x)-x
        base_norm=torch.minimum(amp.lengths(shift),amp.lengths(d))
        for f in [1.,.75,.5]:
            a=amp.shorten(x,d,base_norm,f)
            b=amp.shorten(x,shift,base_norm,f)
            torch.testing.assert_close(amp.lengths(a-x),amp.lengths(b-x))
        mult=np.array([[1,2,3,1],[0,2,1,3],[0,1,2,3]])
        v=np.array([2.,.2,7.,5.])
        np.testing.assert_allclose(amp.stat(mult,v),np.quantile(
            [np.median(np.repeat(v,q)) for q in mult],[.025,.975]))

    def test_three_calculations(self):
        torch.manual_seed(7474)
        n=512
        v={"signed":torch.randn(n,512),"z":torch.randn(n,10)}
        for k in sc.PROBES:
            v["delta_"+k]=torch.randn(n,512)
            v[k+"_response"]=v["delta_"+k].square().mean(1)
        y=torch.arange(n)%10
        st=sc.fit(v,y)
        rows=sc.arrays(v,st)
        rows["label"]=y.numpy()
        rows["pred"]=rows["z"].argmax(1)
        models=ref.build(rows)
        out=ref.calculate(models,rows)
        for k in sc.COLUMNS:
            np.testing.assert_allclose(out[k],rows[k],rtol=7e-7)
        for k in sc.PROBES:
            state,resid=conditional(v["z"],v["delta_"+k],v["z"].argmax(1),st,k)
            np.testing.assert_allclose((state+resid).numpy(),out[k+"_joint"],rtol=1e-8)


if __name__=="__main__":
    unittest.main()
