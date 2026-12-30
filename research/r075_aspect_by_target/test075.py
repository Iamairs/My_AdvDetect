"""无攻击数据依赖的边界与一致性检查。"""

import unittest
from unittest.mock import Mock

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
from threadpoolctl import threadpool_limits

import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import score075 as sc


class Tests(unittest.TestCase):
    def test_bank_ids(self):
        y = np.concatenate([np.full(234 if i < 4 else 233, i, dtype=int) for i in range(10)])
        last = {}
        self.assertEqual(len(b.banks()), 81)
        for item in b.banks():
            ids = item.rows(y)
            self.assertEqual(len(set(ids)), item.n)
            if item.seed:
                self.assertLessEqual(np.ptp(np.bincount(y[ids])), 1)
                self.assertTrue(set(ids) <= last.get(item.seed, set(range(len(y)))))
                last[item.seed] = set(ids)
        self.assertEqual(set(last), set(b.P["seeds"]))

    def test_budget_and_ties(self):
        for neg in [np.arange(472), np.repeat(np.arange(118), 4), np.zeros(472)]:
            pos = np.array([-1, 0, 1, 15, 49, 112, 114, 115, 116, 448, 449, 471, 472])
            y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
            x = np.r_[neg, pos]
            fpr, tpr, _ = roc_curve(y, x, drop_intermediate=False)
            np.testing.assert_allclose(
                sc.metrics(pos, neg), [100 * roc_auc_score(y, x), 100 * tpr[fpr <= 0.05].max()]
            )
        self.assertEqual(sc.threshold(np.arange(472)), 448)
        self.assertEqual(sc.metrics(np.array([448, 449]), np.arange(472))[1], 50)
        self.assertEqual(sc.metrics(np.zeros(3), np.ones(472)), (0, 0))
        self.assertTrue(np.isnan(sc.metrics(np.array([]), np.arange(472))).all())

    def test_one_ulp_at_empirical_cutoff(self):
        # The same normal image is exactly at the boundary in each batch. Never mix their cutoffs.
        left = np.linspace(0.5, 1.5, 472)
        right = left.copy()
        right[448] = np.nextafter(left[448], -np.inf)
        self.assertEqual(int((left > sc.threshold(right)).sum()), 24)
        np.testing.assert_array_equal(left > sc.threshold(left), right > sc.threshold(right))
        for x in [left, right]:
            self.assertEqual(int((x > sc.threshold(x)).sum()), 23)
            self.assertEqual(sc.metrics(x[448:450], x)[1], 50)

    def test_all_rules_and_small_banks(self):
        rng = np.random.default_rng(371)
        pred = np.arange(157) % 10
        angle = np.r_[359.99, 0, 2.5, 7.5, rng.uniform(0, 360, 153)]
        query = rng.normal(size=(len(pred), 96))
        for n in (1, 2, 4, 8, 16, 32, 100):
            y = np.arange(n * 10) % 10
            x = rng.normal(size=(len(y), 96))
            a = rng.uniform(0, 360, len(y))
            ids = np.arange(len(y))
            out = cal.score(dict(label=y, az=a), x, ids, query, pred, angle)
            det = b.s.Gallery(x, y, a, query, pred, angle, ids)
            for i, rule in enumerate(b.RULES.values()):
                original = det.scores(rule)
                np.testing.assert_allclose(out[i], original[:, 0], rtol=1e-11, atol=1e-11)
                if rule.kind == "nearest":
                    self.assertTrue((original[:, 1] == min(n, rule.arg)).all())
            if n <= 4:
                np.testing.assert_array_equal(out, np.repeat(out[:1], len(out), 0))
            if n == 1:
                np.testing.assert_allclose(out[0], np.mean((query - x[pred]) ** 2, 1))

    def test_unordered_and_success(self):
        src = dict(
            ids=np.arange(6),
            scene=np.array(list("abcdef")),
            label=np.zeros(6, int),
            fold=np.zeros(6, int),
            pred=np.zeros(6, int),
        )
        # The last two are respectively a failed source attack and a natural error on the target.
        order = np.array([4, 0, 3, 1, 2, 5])
        attack = {k: v[order] for k, v in src.items()}
        attack.update(pred=np.ones(6, int), success=np.array([1, 1, 1, 1, 0, 1]))
        data = Mock()
        data.subset.side_effect = lambda name, tag: src if tag == "normal" else attack
        base = {k: v[1:].copy() for k, v in src.items()}
        base["pred"][-1] = 1
        name, role, _, keep, matched, info = ev.candidate(data, "vgg19", "resnet18__pgd_4_255", base)
        self.assertEqual((name, role), ("resnet18", "pgd_4_255"))
        np.testing.assert_array_equal(keep, [0, 2, 3])
        np.testing.assert_array_equal(matched, [3, 2, 0])
        self.assertEqual(info, dict(available=5, source_success=4, eligible=3))
        self.assertEqual(ev.candidate(data, "vgg19", "cw", base)[0], "vgg19")

    def test_complete_grid(self):
        for t in b.TARGETS:
            self.assertEqual(len(set(b.groups(t))), 26)
            self.assertFalse(any(k.startswith(t + "__") for k in b.groups(t)))
            direct = ev.listed(t, "direct")
            cross = ev.listed(t, "transfer")
            self.assertEqual(set(direct) & set(cross), {"normal"})
            self.assertEqual(set(direct + cross), {"normal", *b.groups(t)})


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        unittest.main()
