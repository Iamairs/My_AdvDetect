"""Checks specific to the five-center ratio and its post hoc comparison."""

import numpy as np
import pandas as pd
import pytest

from curvature import energies
from relative_peak import BASES, METHOD, calibrate, combined, ratio, summary_location
from settings import CENTERS, SITES, TAGS


def test_four_neighbor_decomposition_and_scale():
    a = np.random.default_rng(7).normal(size=(8, len(SITES), 9))
    first = np.zeros((len(a), len(CENTERS)))
    within = np.zeros_like(first)
    for i, (y, x) in enumerate(CENTERS):
        neighbors = a[:, [SITES.index((y + y1, x + x1)) for y1, x1 in CENTERS[1:]]]
        first[:, i] = ((a[:, i, None] - neighbors) ** 2).mean(axis=(1, 2))
        within[:, i] = neighbors.var(axis=1).mean(axis=1)
    second = energies(a)
    observed = ratio(first, second)
    np.testing.assert_allclose(observed, 1 - within / first)
    np.testing.assert_allclose(observed, ratio(first * 9, energies(3 * a + 0.7)))
    # Each site has its own denominator, including the winning one.
    assert np.any(observed.argmax(1) != second.argmax(1))
    np.testing.assert_array_equal(ratio(first * 0, second * 0), np.zeros_like(first))
    with pytest.raises(ValueError, match="energy bound"):
        ratio(first, 1.01 * first)


def test_single_displaced_feature_impulse_and_constant_features():
    points = np.zeros((2, len(SITES), 2))
    points[0, SITES.index((0, 1))] = [1, 1]
    first = np.zeros((len(points), len(CENTERS)))
    first[0, :2] = [0.25, 1]
    result = ratio(first, energies(points))
    np.testing.assert_array_equal(result, [[0.25, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
    assert result[0].max() == 1 and result[0, 0] == 0.25


def test_only_the_next_untransformed_fold_controls_the_threshold():
    f = np.repeat(np.arange(3), 39)
    z = np.arange(len(f)) / 120
    cut, size = calibrate(z, f)
    assert size == [39] * 3
    np.testing.assert_array_equal(cut, z[[76, 115, 37]])
    w = z.copy()
    w[f != 1] = 0
    assert calibrate(w, f)[0][0] == cut[0]
    assert np.sum(z[f == 1] > cut[0]) == 1
    with pytest.raises(ValueError):
        calibrate(z, f * 0)


def test_location_uses_fixed_opposite_and_same_retained_images():
    old = np.eye(5)[[0, 0, 1, 0]]
    new = np.eye(5)[[1, 4, 1, 1]]
    who = np.array([True, True, True, False])
    cut = np.full(len(who), 0.8)
    row = summary_location("m", "k", (old,) * 3, (new,) * 3, who, cut, cut)
    assert row["n"] == 3 and row["initial_center_n"] == 2
    assert row["returned_n"] == 2 and row["followed_n"] == 1
    assert row["followed"] == 50 and row["new_peak_rate"] == 100


def test_ratio_macro_equally_weights_conditions_and_does_not_skip_empty_cells():
    base, paired, other = [], [], []
    from settings import MODELS

    for name in MODELS:
        for key in [METHOD, *BASES]:
            other.append(dict(model=name, method=key, fpr=4))
            for i, tag in enumerate(TAGS):
                meta = dict(model=name, method=key, attack=tag)
                base.append(
                    dict(
                        **meta,
                        pos=1 if i else 100,
                        tp=0 if i else 100,
                        tpr=0 if i else 100,
                        auc=0.5,
                        tpr5=1,
                        fpr=7 if i >= 6 else 5,
                        fpr_wrong=8,
                    )
                )
                paired.append(
                    dict(
                        **meta,
                        n=0 if i == 6 else 1,
                        before=0,
                        after=0,
                        gained=0,
                        lost=0,
                        before_rate=0,
                        after_rate=0,
                        delta=0,
                    )
                )
    result = combined(*[pd.DataFrame(v) for v in (base, paired, other)])
    q = result[(result.model == "macro") & (result.method == METHOD)].set_index("scope")
    assert q.loc["all", "tpr"] == 12.5 and q.loc["all", "fpr"] == 5
    assert q.loc["four", "before_rate"] == 0
    assert pd.isna(q.loc["l2", "after_rate"]) and pd.isna(q.loc["all", "after_rate"])
