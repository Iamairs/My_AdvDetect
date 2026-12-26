"""Differentiate log relative odds directly and check invariants of the Gram reduction."""
import unittest
import numpy as np
import torch

from contrast053 import operator as derivative_operator, gram, energy, contrast
from confirm053 import combine


class Contrasts(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(5305)
        self.z=self.rng.normal(size=(7,10))
        self.j=self.rng.normal(size=(7,10,18))

    def test_relative_jacobian(self):
        z=torch.tensor(self.z,requires_grad=True)
        w=z.argmax(1)
        def fields(u):
            p=u.softmax(1)
            ratio=p[torch.arange(len(z)),w,None]/p
            x=ratio.scatter(1,w[:,None],2.)
            return (x-1).log()
        out=torch.autograd.functional.jacobian(fields,z)
        jac=torch.stack([out[i,:,i,:] for i in range(len(z))]).numpy()
        np.testing.assert_allclose(jac,derivative_operator(self.z,1.),rtol=1.e-10,atol=1.e-11)

    def test_explicit_energies_and_label_names(self):
        z,j=self.z,self.j
        a=contrast(z,gram(j),gram(j[:,:,:9]),gram(j[:,:,9:]))
        w=derivative_operator(z,1.)
        direct=w@j[:,:,:9]
        frac=((direct-direct.mean(1,keepdims=True))**2).sum((1,2))
        den=((j-j.mean(1,keepdims=True))**2).sum((1,2))
        np.testing.assert_allclose(a["relative"],frac/den,rtol=1e-10)
        perm=self.rng.permutation(10)
        f=j[:,perm]+j[:,0:1]
        b=contrast(z[:,perm]+10,gram(f),gram(f[:,:,:9]),gram(f[:,:,9:]))
        for k in a:
            np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10)

    def test_no_class_anisotropy(self):
        a=np.eye(10)[None].repeat(len(self.z),0)
        v=contrast(self.z,a,.1*a,.3*a)
        np.testing.assert_allclose(v["relative"],v["directional_removed"])
        np.testing.assert_allclose(v["relative"],v["isotropic"])
        z=self.z.copy()
        z[:,1]=1000
        v=contrast(z,a,.1*a,.3*a)
        np.testing.assert_allclose(v["relative"],v["centered"])
        self.assertTrue(np.isfinite(derivative_operator(z*0,1.)).all())

    def test_reassemble_order(self):
        ids=np.array([19,21,31,42,96])
        known=dict(ids=np.array([96,21]),z=np.array([[96],[21]]))
        obs=combine(known,{"z":np.array([[19],[31],[42]])},ids,np.array([4,1]))
        np.testing.assert_array_equal(obs["z"][:,0],ids)


if __name__=="__main__":
    unittest.main()
