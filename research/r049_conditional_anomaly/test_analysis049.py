"""Offline quality checks. No classifier, images or attack generation required."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base049 import Q
from amplitude049 import brightness, apply, KEYS
from audit049 import regress, score
from matched049 import matched, C as MATCH
from spectrum049 import basis, breakdown
from evidence049 import selected


class AnalysisTests(unittest.TestCase):
    def test_zeros(self):
        x = np.zeros((3,1,5,5))
        b = brightness(x)
        self.assertTrue(all(np.isfinite(v).all() for v in b.values()))
        self.assertTrue(np.all(b["median"] == 0))

    def test_curve(self):
        rng = np.random.default_rng(117)
        z = rng.uniform(-2,1,500)
        a = dict(log_median=z)
        expected = np.asarray([0.2,-0.3])
        v = (z-z.mean())/z.std(ddof=1)
        for k in KEYS:
            a[k] = np.exp(2+expected[0]*v+expected[1]*v*v)
        ref = np.ones(len(z),bool)
        coef = regress(a,ref,KEYS[0])
        np.testing.assert_allclose(coef[2:],expected,atol=1e-5)
        params = {"test":("log_median",*coef[:2],np.tile(np.array(coef[2:])[:,None],(1,len(KEYS))))}
        r = apply(a,params)
        np.testing.assert_allclose(r[KEYS[0]+"_test"],score(a,KEYS[0],coef),atol=1e-12)

    def test_same_fit_after_unrelated_evaluation_edit(self):
        rng = np.random.default_rng(9)
        a = dict(log_median=rng.normal(size=60),test=np.exp(rng.normal(size=60)))
        ref = np.arange(60)<40
        prev = regress(a,ref,"test")
        for v in a.values():
            v[~ref] += 6
        np.testing.assert_array_equal(prev,regress(a,ref,"test"))

    def test_class_decomposition(self):
        rng = np.random.default_rng(13)
        y = np.arange(250)%5
        x = rng.normal(size=(250,32))
        m = basis(x,y)
        z = breakdown(x,y,m,slice(120))
        np.testing.assert_allclose(z["semantic"]+z["outside"], z["distance"])
        np.testing.assert_allclose(z["inward"]**2+z["competing"],z["semantic"],atol=1e-9)
        np.testing.assert_allclose(z["ridge_0.1"],z["distance"],atol=1e-9)

    def test_matching_no_overlap(self):
        z = dict(fold=np.array([0,1,1,2]), ids=np.arange(4), pred=np.array([2,2,2,4]),
                 scene=np.array(["a","b","c","d"]), gap=np.full(4,-3.))
        for k in MATCH["scores"]:
            z[k] = np.ones(4)
        a = {k:v[1:2] for k,v in z.items()}
        a.update(success=np.array([True]), a_pos_pred=np.array([2.]))
        rows = [v for v in matched(a,z,"example") if v["method"] == "a_pos_pred"]
        for row in rows:
            self.assertEqual(row["comparisons"],1)
            self.assertEqual(row["above"],1)
        a["gap"] = np.array([-9.])
        row = next(matched(a,z,"example"))
        self.assertEqual(row["matched"],0)
        self.assertTrue(np.isnan(row["above"]))

    def test_confident_filter(self):
        a = dict(fold=np.array([0,1,1,2]), msp=np.array([0.,0.,.1,.6]))
        self.assertEqual(selected(a,"normal","confident").tolist(),[False,True,False,False])


if __name__ == "__main__":
    unittest.main()
