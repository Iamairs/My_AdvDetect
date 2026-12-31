"""Tests on synthetic values and normal chips. None of these use the perturbed evaluation sets."""
import tempfile
import unittest
from pathlib import Path

from local86 import (np, torch, C, A, prior, prev, base, DEVICE, local_ratio, held_class, learned, plans)
from pack86 import FOLDER, load, matrices, CFG
from detect86 import SingleDetector, load_chip
from probes071 import proj_draws


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.measure,cls.head,cls.q),cls.cuts=load()
        cls.x=prior.source_data().clean("cal17")[:8]

    def test_quadratic_calculation(self):
        with np.load(prev.OUT/"params.npz",allow_pickle=False) as f:
            h=f["within_basis"]
            a=f["within_attenuation"]
            with np.load(prev.OUT/"source.npz",allow_pickle=False) as g:
                var=g["var_gaussian"]
                q=matrices(f,var)["matrix"]
        v=np.random.default_rng(A["seed"]).normal(size=(9,len(h)))
        z=v[0]-v[1:].mean(0)
        predicted=z@q@z
        # Explicitly compute all time points first. Independent of the exporter's operation order.
        fields=np.stack([((v@h)*r)@h.T for r in a])
        observed=np.mean((fields[:,0]-fields[:,1:].mean(1))**2/var)
        self.assertAlmostEqual(observed,predicted,places=10)

    def test_no_switch(self):
        cls=torch.tensor([[1,1,1],[2,2,2]])
        torch.testing.assert_close(cls,held_class(cls))
        z=torch.arange(12,dtype=torch.double).reshape(2,3,2)
        center=torch.tensor([[3,4],[2,3],[8,9]],dtype=torch.double)
        def delta(v):
            return v[:,0]-v[:,1:].mean(1)
        torch.testing.assert_close(delta(z),delta(z-center[cls]))

    def test_ratio(self):
        array=np.random.default_rng(A["seed"]).normal(size=(4,9,17))
        actual,a,b=local_ratio(torch.from_numpy(array))
        var=np.var(array[:,1:],axis=1,ddof=1).mean(1)
        dist=((array[:,0]-array[:,1:].mean(1))**2).mean(1)
        np.testing.assert_allclose(actual,np.log(dist+C["eps"])-np.log(1.125*var+C["eps"]))
        np.testing.assert_allclose(a,dist)
        np.testing.assert_allclose(b,var)

    def test_sampler_and_sums(self):
        with torch.inference_mode(),torch.jit.optimized_execution(False):
            x=torch.from_numpy(self.x).to(DEVICE)
            original=proj_draws(x,learned(A["seed"],A["name"]),plans(DEVICE)["proj"])[0]
            for _ in range(3):
                variants=self.measure.sample(x)
                torch.testing.assert_close(variants,original,rtol=0.,atol=0.)
            check=variants.view(len(x),A["draws"],64,2,64,2)
            ref=x.reshape(len(x),1,64,2,64,2).expand_as(check)
            for dim in (3,5):
                torch.testing.assert_close(check.sum(dim),ref.sum(dim),atol=3.e-7,rtol=0.)

    def test_matrix_does_not_need_neural_head(self):
        with tempfile.TemporaryDirectory() as p:
            import shutil
            for k in ("measure.pt","matrix.npy","lock.json"):
                shutil.copyfile(FOLDER/k,Path(p)/k)
            detector=SingleDetector(p,"matrix","cpu")
            answer=detector.detect(self.x[:1])
            self.assertEqual(answer["threshold"],self.cuts[0])
            self.assertTrue(np.isfinite(answer["score"]))
            self.assertEqual(answer["alarm"],answer["score"]>self.cuts[0])
            with self.assertRaises(ValueError):
                detector.detect(self.x[:2])

    def test_format(self):
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/"chip.npy"
            s,g=CFG["chip_size"],CFG["grid"]
            np.save(f,np.rint(self.x[0,0]*g).astype(np.uint8))
            np.testing.assert_allclose(load_chip(f,s,g),self.x[:1])
            for a in (self.x[:2],np.full((s,s),np.nan),np.full((s,s),1.2)):
                np.save(f,a)
                with self.assertRaises(ValueError):
                    load_chip(f,s,g)


if __name__=="__main__":
    unittest.main()
