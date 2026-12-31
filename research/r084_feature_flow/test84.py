"""Geometry, leakage controls and independent checks of fixed models."""
import unittest

from common84 import (np, torch, TIMES, interpolation, normal_sets, norm_state)
from calibrate84 import frozen
from score84 import score, SCORES, components
from fit84 import sample_time


class Geometry(unittest.TestCase):
    def test_line_has_correct_endpoints_and_constant_velocity(self):
        a, b = np.random.default_rng(844).normal(size=(2, 6, 1, 512))
        z = interpolation(a, b-a, TIMES[None, :, None])
        np.testing.assert_allclose(z[:, 0], a[:, 0])
        np.testing.assert_allclose(z[:, -1], b[:, 0])
        vel = np.diff(z, axis=1) / np.diff(TIMES)[None, :, None]
        np.testing.assert_allclose(vel, np.broadcast_to(b-a, vel.shape), atol=1e-13)

    def test_length_and_angle(self):
        a = np.array([[[1., 0.], [0., 1.], [-1., 0.], [3., 0.]]])
        b = np.array([[[1., 0.]]])
        mse, cosine, length, angular = components(a, b)
        np.testing.assert_allclose(cosine, [[0., 1., 2., 0.]], atol=1e-13)
        np.testing.assert_allclose(length, [[0., 0., 0., 2.]])
        np.testing.assert_allclose(angular, [[0., 1., 2., 0.]], atol=1e-13)
        np.testing.assert_allclose(mse, [[0., 1., 2., 2.]])

    def test_timing(self):
        r = torch.tensor([0., .1, .5, .9, 1.])
        torch.testing.assert_close(sample_time(r, "flow"), torch.tensor([0.,0.,.5,1.,1.]))
        torch.testing.assert_close(sample_time(r, "regression"), torch.zeros_like(r))


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nets, cls.p, cls.cuts = frozen()
        sets, _, _ = normal_sets()
        cls.d = {k: v[:9] for k, v in sets["dev"].items()}

    def test_no_context_or_class_labels_and_batch_independence(self):
        full = score(self.nets, self.p, self.d)
        few = score(self.nets, self.p, {k:self.d[k] for k in ("early","deep","signed")}, batch=1)
        for k in full:
            np.testing.assert_allclose(full[k], few[k], atol=1e-11, rtol=1e-11)
        for k in ("mean_error", "spread", "flow", "regression", "md_signed"):
            self.assertIn(k, SCORES)
        col = lambda name: full["values"][:, SCORES.index(name)]
        np.testing.assert_allclose(col("mean_error") + col("spread"), col("flow"))
        np.testing.assert_allclose((col("start") + col("end")) / 2, col("endpoint_avg"))

    def test_forward_is_differentiable(self):
        a = torch.tensor(self.d["early"], dtype=torch.float64, requires_grad=True)
        b = torch.tensor(self.d["deep"], dtype=torch.float64, requires_grad=True)
        t = torch.from_numpy(TIMES).reshape(1, -1, 1)
        target = b[:, None] - a[:, None]
        z = interpolation(a[:, None], target, t)
        z = (z-torch.from_numpy(self.p["center"])) / torch.from_numpy(self.p["scale"])
        v = self.nets["flow"](z, t)
        loss = (v - target).square().mean((1, 2))
        actual = score(self.nets, self.p, self.d)["values"][:, 0]
        np.testing.assert_allclose(loss.detach().numpy(), actual)
        for g in torch.autograd.grad(loss.sum(), (a, b)):
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)

    def test_independent_time_points(self):
        a, b = [self.d[k].astype(float) for k in ("early", "deep")]
        path = score(self.nets, self.p, self.d)
        for i, t in enumerate(TIMES):
            x = norm_state((1-t)*a + t*b, self.p)
            z = self.nets["flow"](torch.from_numpy(x), torch.tensor([[t]], dtype=torch.float64)).numpy()
            np.testing.assert_allclose(((z - b + a)**2).mean(-1), path["mse"][:, i], atol=1e-13)
            np.testing.assert_allclose(1-(z*(b-a)).sum(1)/np.linalg.norm(z,axis=1)/
                                       np.linalg.norm(b-a,axis=1), path["cos"][:, i], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
