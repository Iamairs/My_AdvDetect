"""Mechanism checks without reading evaluation inputs."""
import unittest
from common85 import np, torch, K, TS, W, F, pairs, previous, trained, endpoints, base
from score85 import score, fields, gaussian_residual, displacement, SCORES
from calibrate85 import frozen
from fit85 import scale_loss
from shape85 import fit, score as shape_score


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args, cls.cuts = frozen()
        cls.pack = {k:x[:11] for k,x in base.normal_sets()[0]["dev"].items()
                    if k in ("early","deep","signed")}

    def test_loss_minimum(self):
        z = torch.tensor([.3,.7],dtype=torch.float64,requires_grad=True)
        obs = torch.ones((2,2))*z.detach().exp()
        obs[0] *= .5
        obs[1] *= 1.5
        scale_loss(z,obs).backward()
        np.testing.assert_allclose(z.grad.numpy(),0.,atol=1.e-12)

    def test_gaussian_posterior(self):
        par = self.args[1]
        x = np.random.default_rng(7).normal(size=(4,W))
        c = np.arange(len(x))
        u = par["within_basis"]
        eig = 1./par["precision"] - F["control_ridge"]
        cov = (u*eig) @ u.T
        q = (x-par["means"][c]).T
        residual = gaussian_residual(par,x,c)
        for j,t in enumerate(TS):
            noise = pairs(2)[:,None]
            m = t*t*cov + (1-t)**2*np.eye(W)
            def predict(eps):
                return t*cov @ np.linalg.solve(m,t*q + (1-t)*eps)
            np.testing.assert_allclose(residual[:,j],(q-.5*(predict(noise)+predict(-noise))).T,
                                       rtol=1.e-9,atol=1.e-10)

    def test_null_token_and_symmetry(self):
        nets, par, _, _ = self.args
        x = displacement(*endpoints(self.pack),par)
        label = np.arange(len(x))%K
        r = pairs(F["score_noise_seed"])
        with torch.no_grad():
            a = fields(nets["transport"],x,label,r)
            b = fields(nets["transport"],x,label,-r)
            c = fields(nets["transport"],x,(label+1)%K,r)
        for j in (0,1,3):
            np.testing.assert_allclose(a[j],b[j],atol=1.e-11)
        np.testing.assert_array_equal(a[1], c[1])
        self.assertGreater(abs(a[0]-c[0]).mean(),.001)

    def test_single(self):
        a = score(*self.args,self.pack)
        b = score(*self.args,self.pack,batch=1)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1.e-10, rtol=1.e-10)

    def test_scale_does_not_see_endpoint(self):
        a = score(*self.args,self.pack)["values"]
        b = score(*self.args,{**self.pack,"deep":self.pack["deep"][::-1]})["values"]
        for key in ("expected_mse","expected_cosine"):
            np.testing.assert_array_equal(a[:,SCORES.index(key)],b[:,SCORES.index(key)])

    def test_profile(self):
        from shape85 import KEYS
        gen = np.random.default_rng(7)
        d = {k:np.exp(gen.normal(size=(50,5))) for k in KEYS}
        par = fit(d)
        g = np.geomspace(.001,1000,50)[:,None]
        a = shape_score(d,par)
        b = shape_score({k:g*v for k,v in d.items()},par)
        np.testing.assert_allclose(a[:,::4],b[:,::4],atol=1.e-11)
        self.assertTrue(np.max(abs(a[:,1::4]-b[:,1::4])) > 1.)


if __name__=="__main__":
    unittest.main()
