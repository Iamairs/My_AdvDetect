"""端点差异读法、分母退化及分类器单图接口的输入契约。"""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from symmetry073 import ratio
from detect073 import read_chip


class Endpoints(unittest.TestCase):
    def test_endpoints(self):
        x = np.array([[0, 0], [0, 0], [2, 2], [1, 1], [1, 0]], dtype=float)
        mid = np.array([[0, 0], [1, 1], [1, 1], [1, 1], [1, 1]], dtype=float)
        expected = np.array([0, 0, 1, 0.5, 1 / 6])
        for a, c in [(x, mid), (-x, mid - x), (5 * x, 5 * mid)]:
            np.testing.assert_allclose(ratio(a, c), expected)

    def test_single_image(self):
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp) / "image.npy"
            x = np.full((128, 128), 128, dtype=np.uint8)
            np.save(f, x)
            a = read_chip(f)
            self.assertEqual(a.dtype, np.float32)
            self.assertEqual(a.shape, (1, 1, 128, 128))
            np.testing.assert_allclose(a, 128 / 255)
            for v in [x.astype(float), np.zeros((2, 128, 128)), np.full((128, 128), np.nan)]:
                np.save(f, v)
                with self.assertRaises(ValueError):
                    read_chip(f)


if __name__ == "__main__":
    unittest.main()
