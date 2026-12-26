import unittest

import numpy as np

from conditional053 import Z, prepare, pooled, apply, train_class, score_class, batch_score


class ConditionalTests(unittest.TestCase):
    def test_pooled_and_class_inverse(self):
        rng=np.random.default_rng(539)
        data=rng.normal(size=(40,10,16))
        x=prepare({"j":data},False)
        u=prepare({"j":data*3+data[:,:1]},False)
        np.testing.assert_allclose(x,u,atol=1.e-13)
        train,dev=x[:30],x[30:]
        w,_=pooled(train)
        q=apply(train,w)
        f=q.reshape(-1,16)
        np.testing.assert_allclose(f.T@f/len(q),np.eye(16),atol=1.e-12)
        models=[train_class(q[i::2]) for i in range(2)]
        classes=np.arange(len(dev))%2
        results=batch_score(models,apply(dev,w),classes)
        def gram(a):
            return (a.transpose(0,2,1)@a).mean(0)
        rho=Z["shrink_global"]
        for i,c in enumerate(classes):
            g=rho*gram(train)+(1-rho)*gram(train[c::2])
            direct=np.trace(dev[i]@np.linalg.solve(g,dev[i].T))
            self.assertAlmostEqual(results["predicted"][i],direct,places=10)

    def test_constant_class(self):
        x=np.eye(6)[:,None,:]
        w,_=pooled(x)
        a=apply(x,w)
        d=score_class(a,train_class(a))
        np.testing.assert_allclose(d["preference"],np.ones(len(a)))
        np.testing.assert_allclose(d["pooled_energy"],6.)


if __name__=="__main__":
    unittest.main()
