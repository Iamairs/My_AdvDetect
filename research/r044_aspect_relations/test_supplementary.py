"""Boundary tests for recalibration and exact paired panel weighting."""

import numpy as np
import pandas as pd
import pytest

from operating_points import thresholds
from relative_analysis import NAMES, measure_panels
from relative_peak import BASES, METHOD, combined
from settings import MODELS, TAGS
from verify_relative import auc_from_ranks


def test_calibration_ties_integer_boundary_and_small_fold():
    # n=99, the 95th entry is tied. A strict inequality keeps the ties below the alarm.
    v = np.minimum(np.arange(99), 94)
    j, line = thresholds(v, 5)
    assert (j, line) == (95, 94) and (v > line).sum() == 0
    assert thresholds(np.arange(100), 1) == (100, 99)
    with pytest.raises(ValueError, match="insufficient calibration"):
        thresholds(np.arange(50), 1)


def test_addendum_preserves_panel_and_scene_weights():
    a = np.array([0, 1, 2])
    b = np.array([1, 2])
    scenes = np.array([0, 1, 1])
    old = np.array([[1], [0], [0]], dtype=bool)
    new = np.array([[0], [1], [0]], dtype=bool)
    weights = np.array([[1, 1], [0, 2]])
    results = measure_panels(
        [(key, [(a, False), (b, True)]) for key in NAMES], [old, new], scenes, weights
    )
    np.testing.assert_allclose(results[:, 0, 0], 100 * (1 / 3 + 1 / 2) / 2)
    np.testing.assert_allclose(results[:, 1, 0], 25)
    assert auc_from_ranks(np.array([0, 1]), np.array([1, 2])) == 0.875


def test_smaller_panel_excludes_other_models_in_every_method():
    kept = MODELS[:2]
    q, b, e = [], [], []
    for name in kept:
        for k in [*BASES, METHOD]:
            e.append(dict(model=name, method=k, fpr=5))
            for t in TAGS:
                m = dict(model=name, method=k, attack=t)
                q.append(dict(**m, pos=10, tp=6, tpr=60, auc=0.7, tpr5=61, fpr=1, fpr_wrong=10))
                b.append(
                    dict(
                        **m,
                        n=5,
                        before=4,
                        after=3,
                        before_rate=80,
                        after_rate=60,
                        delta=-20,
                        gained=0,
                        lost=1,
                    )
                )
    frames = [pd.DataFrame(x) for x in (q, b, e)]
    out = combined(*frames, names=kept)
    r = out[(out.model == "macro") & (out.scope == "four") & (out.method == METHOD)].iloc[0]
    assert r.n == 30 and r.pos == 60 and r.after == 18
    with pytest.raises(ValueError, match="coverage"):
        combined(*frames)
