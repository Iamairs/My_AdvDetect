"""分母、相同场景、重采样与配对方向的独立小例子。"""

import numpy as np
import pandas as pd
from settings import TAGS
from reports_io import paired
from shift import pair_mask
from stability import scene_counts
from summarize import summary


def test_same_image_gains_losses_and_empty_panel():
    a = np.array([True, False, True, False, False])
    b = np.array([False, True, True, True, False])
    result = paired(a, b)
    assert result["both"] == 1 and result["gained"] == 2 and result["lost"] == 1
    assert result["neither"] == 1 and np.isclose(result["delta"], 20)
    empty = paired(a[:0], b[:0])
    assert np.isnan(empty["after_rate"]) and empty["n"] == 0


def test_shift_partition_when_both_fail():
    a = np.array([True, True, True, True, False])
    good = np.array([True, False, True, False, True])
    wrong = np.array([True, True, False, False, True])
    keep, miss_clean, restored = pair_mask(a, good, wrong)
    assert np.flatnonzero(keep).tolist() == [0]
    assert np.flatnonzero(miss_clean).tolist() == [1, 3]
    assert np.flatnonzero(restored).tolist() == [2]


def test_scene_counts_use_one_weight_for_repeated_observations():
    c = dict(scene=np.array(["A", "A", "B"]), success=np.array([True, False, True]))
    g = {k: np.arange(3) for k in [*TAGS, "normal", "external"]}
    flags = {"k": np.array([False, True, True])}
    mat = scene_counts(np.array(["A", "B"]), c, g, ["k"], flags)
    np.testing.assert_array_equal(mat[0], [[1, 0], [1, 1]])
    np.testing.assert_array_equal(mat[-1], [[2, 1], [1, 1]])
    draw = np.array([2.0, 0.0]) @ mat
    np.testing.assert_array_equal(draw[0], [2, 0])
    np.testing.assert_array_equal(draw[-1], [4, 2])


def test_macro_rate_is_not_pooled_and_regular_fpr_is_not_attack_average():
    from settings import MODELS
    from catalog import FIVE

    rows = []
    for name in MODELS:
        for i, k in enumerate(TAGS):
            rows.append(
                dict(
                    model=name,
                    method=FIVE,
                    attack=k,
                    pos=10 if i < 6 else 2,
                    tp=10 if i < 6 else 0,
                    tpr=100 if i < 6 else 0,
                    auc=0.8,
                    tpr5=70,
                    tpr_all=71,
                    auc_all=0.86,
                    fpr=5 if i < 6 else 7,
                    fpr_wrong=4 if i < 6 else 6,
                )
            )
    ext = pd.DataFrame([dict(model=m, method=FIVE, fpr=9) for m in MODELS])
    out = summary(pd.DataFrame(rows), ext)
    row = out[(out.model == "macro") & (out.scope == "all")].iloc[0]
    assert row.tpr == 75 and row.fpr == 5 and row.fpr_wrong == 4 and row.external == 9
    assert row.tp == 240 and row.pos == 256
