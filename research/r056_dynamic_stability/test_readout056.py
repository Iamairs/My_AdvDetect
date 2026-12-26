"""CPU regression tests for screening, split isolation and logistic score accounting."""

import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from capture056 import I, l2_noise
from readout056 import (
    PAPER,
    align,
    auc,
    current_predictions,
    partition,
    project_result,
    scan,
    scores,
    select_features,
    threshold,
    triplet,
)


def toy():
    # Parent IDs are intentionally permuted in the smaller supplementary archive.
    ids = np.arange(180)
    n = dict(ids=ids, scene=ids // 3, fold=ids // 60, label=ids % 10, pred=ids % 10)
    idx = np.random.default_rng(561).permutation(len(ids))[:120]
    a = {k: v[idx].copy() for k, v in n.items()}
    q = {k: v.copy() for k, v in a.items()}
    a["pred"] = (a["label"] + 1) % 10
    a["success"] = a["historical_success"] = np.ones(len(idx), bool)
    a["logits"] = np.broadcast_to(
        np.eye(10)[a["pred"]][:, None, None, :], (len(idx), I["loops"], 2, 10)
    )
    d = {"normal": n, "cw": a, "noise_cw": q}
    v = {k: s["ids"][:, None].astype(float) / 180 for k, s in d.items()}
    v["noise_cw"] += 0.4
    v["cw"] += 1.2
    return d, v


class TestReadout(unittest.TestCase):
    def test_triplets_stay_together(self):
        d, v = toy()
        align(d["normal"], d["cw"], d["noise_cw"])
        d["cw"]["success"][0] = False
        ids = d["cw"]["ids"]
        include = d["normal"]["fold"] == 2
        g = triplet(d, v, "cw", include)
        np.testing.assert_array_equal(g.ids, ids[1:][include[ids[1:]]])
        np.testing.assert_allclose(g.noisy - g.clean, 0.4)
        np.testing.assert_allclose(g.pos - g.clean, 1.2)

    def test_mismatch_rejected(self):
        d, _ = toy()
        d["noise_cw"]["scene"][7] += 1
        with self.assertRaisesRegex(ValueError, "noise mismatch"):
            align(d["normal"], d["cw"], d["noise_cw"])

    def test_current_selection_is_separate(self):
        d, _ = toy()
        d["cw"]["success"][0] = False
        result = current_predictions(d, ["cw"])
        self.assertTrue(result["cw"]["success"][0])
        self.assertFalse(d["cw"]["success"][0])
        d["cw"]["pred"][5] = d["cw"]["label"][5]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            current_predictions(d, ["cw"])

    def test_scene_holdout(self):
        d, v = toy()
        part = partition(d["normal"])
        count = np.zeros(len(part), int)
        for k in range(PAPER["folds"]):
            tr = triplet(d, v, "cw", part != k)
            te = triplet(d, v, "cw", part == k)
            count[te.ids] += 1
            self.assertFalse(set(tr.ids // 3) & set(te.ids // 3))
        np.testing.assert_array_equal(np.flatnonzero(count), np.sort(d["cw"]["ids"]))
        self.assertEqual(count.max(), 1)

    def test_held_data_do_not_affect_head_or_cut(self):
        d, v = toy()
        train = d["normal"]["fold"] == 0
        out, head, m = scores(d, v, train, ["cw"], "full")
        sel = triplet(d, v, "cw", train)
        x = np.concatenate([sel.pos, sel.clean, sel.noisy])
        self.assertEqual(m, len(x) // 3)
        np.testing.assert_allclose(head["mean"], x.mean(axis=0))
        np.testing.assert_allclose(head["scale"], x.std(axis=0))
        rows, _, _, cuts = project_result(d, v, ["cw"], "cw", "full", [0.05])
        self.assertEqual(rows[0]["always_wrong"], rows[0]["n"])
        self.assertEqual(rows[0]["normal_n"], 60)
        self.assertGreater(out["cw"].mean(), out["normal"].mean())
        for k, vv in v.items():
            vv[d[k]["fold"] == 2] *= -250
        _, _, after, cuts2 = project_result(d, v, ["cw"], "cw", "full", [0.05])
        self.assertEqual(head, after)
        self.assertEqual(cuts, cuts2)

    def test_threshold_strict_and_ties(self):
        z = np.arange(100)
        self.assertEqual(threshold(z, 0.05), 95)
        self.assertEqual(scan(z, 0.05), 94)
        z[94:98] = 97
        self.assertEqual(np.sum(z > threshold(z, 0.05)), 2)
        self.assertEqual(np.sum(z > scan(z, 0.05)), 2)
        with self.assertRaises(ValueError):
            threshold(z[:4], 0.01)

    def test_auc_with_ties(self):
        rng = np.random.default_rng(562)
        for a, b in [(120, 723), (4, 2), (1, 5)]:
            x, y = rng.integers(0, 10, a), rng.integers(0, 10, b)
            ref = roc_auc_score(np.r_[np.ones(a), np.zeros(b)], np.r_[x, y])
            self.assertAlmostEqual(auc(x, y), ref)
        self.assertTrue(np.isnan(auc([], [1])))

    def test_feature_axis_order(self):
        x = np.arange(3 * 10 * 2 * 2 * 3).reshape(3, 10, 2, 2, 3)
        t = dict(features=x)
        for key, ref in {
            "full": x[..., 0],
            "first": x[:, 0, :, :, 0],
            "pixels": x[:, :, 0, :, 0],
            "logits": x[:, :, 1, :, 0],
            "composed": x[:, :, :, 0, 0],
            "generated": x[:, :, :, 1, 0],
        }.items():
            np.testing.assert_array_equal(select_features(t, key), ref.reshape(3, -1))
        np.testing.assert_array_equal(
            select_features(t, "full", "l1", 2), x[:, :2, :, :, 1].reshape(3, -1)
        )

    def test_random_control_after_clipping(self):
        x = np.zeros((20, 1, 12, 12), dtype=np.float32)
        x[:, :, :6, :] = 1
        target = np.linspace(0, 0.9, len(x)).astype(np.float32)
        y, err = l2_noise(x, target, np.random.default_rng(563))
        self.assertLess(err, 1e-5)
        self.assertTrue(y.min() >= 0 and y.max() <= 1)
        np.testing.assert_allclose(
            np.linalg.norm((y - x).reshape(len(x), -1), axis=1), target, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
