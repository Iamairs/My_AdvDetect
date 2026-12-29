"""单元测试只使用合成特征和正常样本。"""

import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import study072 as s
import spacing072 as spacing
import measure072 as m


class Geometry(unittest.TestCase):
    def test_ties_and_wrap(self):
        a = np.array([153.491989, 359.0, 2.0, 0.0, 180.0])
        b = np.array([93.491989, 2.0, 359.0, 180.0, 0.0])
        np.testing.assert_array_equal(s.exact_delta(a, b), [60, 3, 3, 180, 180])
        np.testing.assert_array_equal(s.exact_delta(a, b), s.exact_delta(b, a))
        np.testing.assert_array_equal(s.l.bins(np.array([359.9, 357.5, 2.5, 7.5])), [0, 0, 0, 2])

    def test_class_counts_and_nesting(self):
        y = np.repeat(np.arange(10), 200)
        for seed in s.G["seeds"]:
            prev = np.arange(len(y))
            for n in s.G["sizes"]:
                ids = s.subset(y, n, seed)
                self.assertTrue(set(ids) <= set(prev))
                self.assertLessEqual(np.ptp(np.bincount(y[ids])), 1)
                prev = ids

    def test_affine_constraints(self):
        rng = np.random.default_rng(71)
        for count in [1, 2, 3, 4, 8, 32]:
            x = rng.normal(size=(count, 96))
            z = rng.normal(size=(7, 96))
            geom = s.principal(x)
            m, v, limit = geom
            self.assertEqual(len(v), min(3, count - 1))
            q = z - m
            allowed = np.clip(q @ v.T, -limit, limit)
            expected = ((q - allowed @ v) ** 2).mean(1)
            np.testing.assert_allclose(s.residual(z, geom), expected, rtol=1e-11, atol=1e-11)

    def test_selection(self):
        raw = s.f.get("train")
        rng = np.random.default_rng(71)
        n = 37
        q = rng.normal(size=(n, 96))
        classes = np.arange(n) % 10
        az = rng.uniform(0, 360, n)
        az[:3] = [0, 359.999999, 2.5]
        for size in (2334, 512, 40, 10):
            ids = np.arange(size) if size == 2334 else s.subset(raw["label"], size, s.G["seeds"][0])
            y = raw["label"][ids]
            x = rng.normal(size=(size, 96))
            train = raw["az"][ids]
            gal = s.Gallery(x, y, train, q, classes, az, ids)
            for rule in s.Bank("full" if size == 2334 else "nested", size).rules():
                seen = np.zeros(n, int)
                for queries, chosen in gal.groups(rule):
                    seen[queries] += 1
                    self.assertEqual(len(np.unique(chosen)), len(chosen))
                    for j in queries:
                        self.assertTrue((y[chosen] == classes[j]).all())
                        if rule.kind == "all":
                            self.assertEqual(len(chosen), (y == classes[j]).sum())
                            continue
                        if rule.kind == "shuffle":
                            self.assertEqual(len(chosen), 32)
                            continue
                        center = ((round(az[j] / 5) * 5) + rule.bias) % 360
                        actual_delta = np.minimum(np.abs(az[j] - train), 360 - np.abs(az[j] - train))
                        far = np.round(actual_delta, 6) >= rule.gap
                        in_class = y == classes[j]
                        if rule.kind == "random_drop":
                            removal = int((~far & in_class).sum())
                            far[:] = True
                            far[gal.permutation(rule.rep)[np.flatnonzero(in_class)][:removal]] = False
                        eligible = np.flatnonzero(in_class & far)
                        distance = abs((center - train[eligible] + 180) % 360 - 180)
                        order = np.argsort(distance, kind="stable")
                        near = (distance <= rule.arg).sum()
                        k = rule.arg
                        if rule.kind == "adaptive":
                            k = min(32, max(4, near))
                        if rule.kind == "tight":
                            k = min(32, max(1, near))
                        if rule.kind == "typical":
                            k = gal.typical
                        np.testing.assert_array_equal(chosen, eligible[order[:k]])
                np.testing.assert_array_equal(seen, np.ones(n))

    def test_regular_spacing(self):
        labels = np.repeat(np.arange(10), 240)
        az = np.tile(np.arange(240) * 1.5, 10)
        for count in [10, 40, 80, 512, 1600]:
            chosen = spacing.allocate(labels, az, count, s.G["seeds"][0])
            self.assertEqual(len(set(chosen)), count)
            np.testing.assert_array_equal(chosen, spacing.allocate(labels, az, count, s.G["seeds"][0]))
            idx = s.subset(labels, count, s.G["seeds"][0])
            np.testing.assert_array_equal(np.bincount(labels[idx]), np.bincount(labels[chosen]))
            for c in range(10):
                sub = az[chosen[labels[chosen] == c]]
                gap = np.diff(np.r_[sub, sub[0] + 360])
                self.assertLessEqual(np.max(abs(gap - 360 / len(sub))), 1.50001)

    def test_roc_ties_and_cut(self):
        self.assertEqual(m.auc(np.array([1, 2]), np.array([0, 1, 2])), 100 * 4 / 6)
        cuts = m.cutoffs([2, 5], np.arange(472))
        self.assertEqual(cuts, dict(fixed=2, strict=5, equal=448, equal1=467))
        self.assertEqual(s.l.cutoff(np.arange(324), 0.05), 308)
        self.assertEqual(s.l.cutoff(np.arange(324), 0.01), 321)


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        unittest.main()
