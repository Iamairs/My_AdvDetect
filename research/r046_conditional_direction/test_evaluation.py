"""Run with unittest, no archives or CUDA required."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics046 import METHODS, TAGS, Q8, S, cutoff, thresholds, evaluate, auc
from variance import eligible, variance_table
from intervals046 import weighted_cutoffs, ratio, roc_draws


class CalibrationTests(unittest.TestCase):
    def test_cluster_draws_against_explicit_resampling(self):
        # Unequal scene sizes, ties and a missing group in the attacked subset.
        rng = np.random.default_rng(123)
        levels = np.repeat(np.arange(9), np.arange(10, 19))
        z = rng.integers(0, 20, size=len(levels))
        group = np.repeat(np.arange(8), np.arange(2, 10))
        pos = rng.integers(0, 25, size=len(group))
        draws = rng.multinomial(9, np.full(9, 1 / 9), 53)
        cut = weighted_cutoffs(z, levels, draws)
        fixed = ratio(pos > 17, group, draws)
        roc = roc_draws(pos, cut, group, draws)
        for i, w in enumerate(draws):
            raw = np.repeat(z, w[levels])
            repeated = np.repeat(pos, w[group])
            self.assertEqual(cut[i], cutoff(raw, False))
            self.assertAlmostEqual(fixed[i], (repeated > 17).mean())
            self.assertAlmostEqual(roc[i], (repeated > cut[i]).mean())

    def test_out_of_fold_and_strict_ties(self):
        z = np.tile(np.arange(100), 3) + np.repeat([0, 1000, 2000], 100)
        rows = {"score": z, "fold": np.repeat(np.arange(3), 100)}
        np.testing.assert_array_equal(thresholds(rows, "score"), [1095, 2095, 95])
        self.assertEqual(cutoff(np.arange(100), False), 94)
        self.assertEqual(cutoff(np.ones(100)), 1)
        self.assertTrue(auc(np.array([0, 1]), np.array([0, 1])) == .5)
        self.assertTrue(auc(np.array([3, 4]), np.array([1, 2])) == 1)

    def test_conditional_variance_loss(self):
        n = 100
        slope = np.linspace(.1, .9, n)[:, None]
        x = dict(ids=np.arange(n), proj=slope * (8 / 255) ** 2, slope=slope,
                 grad=slope, standard=np.ones_like(slope), signed=np.sqrt(slope))
        r, bins, _ = variance_table(x, 8)
        self.assertGreater(r["gain_raw"], 0)
        self.assertTrue(eligible(dict(r, same_pair=1, flip_correct=0)))
        self.assertFalse(eligible(dict(r, same_pair=.1, flip_correct=0)))
        self.assertTrue(all(abs(t["ratio"] - 1) < 1e-9 for t in bins))

    def test_complete_accounting(self):
        def fake(_, tag):
            n = 180
            i = np.arange(n)
            t = tag.removeprefix(Q8)
            is_attack = t in TAGS
            pred = i % 9 == 0
            success = ~pred if is_attack else np.zeros(n, bool)
            score = 1 + i % 60
            if is_attack:
                pred = np.ones(n, bool)
                score += 100
            if tag.startswith(Q8):
                pred = pred & (i % 2 == 0)
            v = dict(pred=pred, success=success, label=np.zeros(n), ids=i, scene=i // 3,
                     fold=i // 60, same_pair=np.ones((n, 1), bool), disjoint=np.zeros((n, 1), bool),
                     serial=(i % 12).astype(str))
            for k in METHODS:
                if (t in S["ordinary"] or (is_attack and t not in S["cross_roles"])) and k.startswith("other_"):
                    continue
                v[k] = score if k in ("low_confidence", "low_margin") else score[:, None]
            return v

        with tempfile.TemporaryDirectory() as t, patch("metrics046.scores_for", fake), patch("builtins.print"):
            path = Path(t)
            rows = evaluate(["test"], True, path)
            summary = rows.loc[(rows.model == "mean") & (rows.method == "standard")].iloc[0]
            self.assertEqual(summary["eight"], 1)
            self.assertEqual(summary["normal"], 2 / 60)
            q = pd.read_csv(path / "quantized.csv", encoding="utf-8")
            self.assertTrue((q.before == 160).all() and (q.common == 80).all())
            self.assertTrue((q.flipped == 0).all())


if __name__ == "__main__":
    unittest.main()
