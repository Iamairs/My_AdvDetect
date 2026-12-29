"""中心回填必须落在预先定义的反射不动点。"""

import unittest
import torch
from torch.nn.functional import avg_pool2d, pixel_unshuffle
from centre073 import fill
from ops073 import BlindCentre, mirror, base as b, T
from probes071 import mask_proj
from errors073 import concordance
import numpy as np


class CentreTests(unittest.TestCase):
    def test_fixed_point_and_blindness(self):
        b.setup(T["seed"])
        x = torch.rand(5, 1, 128, 128)
        x[0] = 0
        x[1] = 1
        net = BlindCentre().eval()
        with torch.no_grad():
            net.net.end[-1].weight.normal_(0, 0.2)
            for parity in (0, 1):
                for m in (net, None):
                    y = fill(x, m, parity)
                    self.assertTrue((y >= 0).all() and (y <= 1).all())
                    torch.testing.assert_close(x[:2], y[:2])
                    self.assertFalse(torch.equal(x, y))
                    for pool in ((1, 2), (2, 1)):
                        torch.testing.assert_close(avg_pool2d(y, pool), avg_pool2d(x, pool))
                    mask = mask_proj(x.device, parity).expand_as(pixel_unshuffle(x, 2))
                    torch.testing.assert_close(
                        pixel_unshuffle(y, 2)[~mask], pixel_unshuffle(x, 2)[~mask], atol=0, rtol=0
                    )
                    for z in (fill(y, m, parity), mirror(y, m, parity), fill(mirror(x, m, parity), m, parity)):
                        torch.testing.assert_close(z, y, atol=1e-5, rtol=1e-5)

    def test_each_input_has_one_vote(self):
        a = np.array([1.0, 1.0, 0.0])
        q = np.array([1.0, 2.0, 0.0])
        mask = np.array([[1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool)
        self.assertAlmostEqual(concordance(a, q, mask), (0.25 + 1) / 2)
        self.assertTrue(np.isnan(concordance(a, q, mask & False)))


if __name__ == "__main__":
    unittest.main()
