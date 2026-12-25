"""Synthetic checks independent of the SAR corpus."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from geometry048 import fit_geometry,distances,spatial_scores,centered,static_scores
from capture048 import top_gap,noise_pair


class FeatureTests(unittest.TestCase):
    def test_top_gap(self):
        a=torch.arange(2*3*16*16).reshape(2,3,16,16).float().remainder(13)
        a[:,:,8:]=0
        z=F.max_pool2d(a,3,2,1)
        ref=F.unfold(a,3,padding=1,stride=2).view(2,3,9,8,8).topk(2,2).values
        torch.testing.assert_close(top_gap(a,z),ref[:,:,0]-ref[:,:,1])

    def test_symmetric_range(self):
        x=torch.linspace(0,1,200)
        p,n=noise_pair(x,torch.arange(200)%2*2-1)
        torch.testing.assert_close((p+n)*.5,x)
        self.assertTrue(all(q.min()>=0 and q.max()<=1 for q in (p,n)))

    def test_head_conditioning(self):
        rng=np.random.default_rng(1)
        f=rng.normal(size=(100,16,20))
        weights=rng.normal(size=(4,20))
        h=f.mean(1)
        obs=dict(spatial=f,h=h,logits=h@weights.T)
        g=fit_geometry(obs,np.arange(len(f))%4,weights)
        cols=weights*g["sd"]
        cov=np.linalg.inv(g["prec"])
        z=centered(h,g)
        r=z[:,None]-g["means"]
        projection=cov@cols.T@np.linalg.inv(cols@cov@cols.T)
        residual=r-r@cols.T@projection.T
        expected=((residual@g["prec"])*residual).sum(2).min(1)
        got=static_scores(obs,g)["head_conditional"]
        np.testing.assert_allclose(got,expected,atol=1e-11)

    def test_unequal_spatial_pairs(self):
        rng=np.random.default_rng(100)
        v=rng.normal(size=(10,16,8))
        model=dict(positions=np.zeros((1,16,8)),local_prec=np.eye(8))
        out=spatial_scores(v,model,np.zeros(10,int))
        gram=v@v.transpose(0,2,1)
        expected=gram[:,~np.eye(16,dtype=bool)].mean(1)
        np.testing.assert_allclose(out["cross"],expected,atol=1e-12)
        np.testing.assert_allclose(out["coherence"],expected/out["local_avg"],atol=1e-12)


if __name__=="__main__":
    unittest.main()
