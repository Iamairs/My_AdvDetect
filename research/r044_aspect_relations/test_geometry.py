"""Synthetic tests for the two reference-based hypotheses."""

import numpy as np
from scipy.stats import spearmanr, rankdata

from relations import select, scramble, distances, standardize, disagreement, RelationFits
from curves import Curve, basis, GRID, agreement, angular_loss, scores


def test_circular_selection_and_no_duplicate():
    az = np.array([3, 10, 359, 80, 90, 91, 20, 70])
    groups = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    x = select(az, groups, [1, 361, -359], k=3)
    np.testing.assert_array_equal(x, [[2, 1, 0]] * 3)
    own = select(az, groups, [1, 1], predicted=[0, 1], k=2)
    np.testing.assert_array_equal(own, [[2, 1], [0, 3]])
    balanced = select(az, groups, [1], balanced=True)
    np.testing.assert_array_equal(balanced, [[2, 1, 6, 0, 3, 4]])
    null = scramble(az, groups, 7)
    for cls in (0, 1):
        assert sorted(az[groups == cls]) == sorted(null[groups == cls])


def test_row_normalization_and_ties():
    a = np.array([[1.0, 3.0, 3.0, 4.0]])
    b = np.array([[5.0, 3.0, 2.0, 1.0]])
    np.testing.assert_allclose(standardize(a), standardize(7 * a + 13))
    assert np.isclose(
        disagreement(standardize(a), standardize(b))[0], 1 - np.corrcoef(a[0], b[0])[0, 1]
    )
    ra, rb = (standardize(rankdata(v, axis=1)) for v in (a, b))
    assert np.isclose(disagreement(ra, rb)[0], 1 - spearmanr(a[0], b[0]).statistic)
    assert disagreement(standardize(np.ones_like(a)), standardize(b))[0] == 1
    q = distances(np.array([[0, 0]]), np.array([[0, 2], [3, 4]]), np.array([[1, 0]]))
    np.testing.assert_array_equal(q, [[5.0, 2.0]])


def test_refitting_does_not_read_query_labels_or_other_queries():
    rng = np.random.default_rng(16)
    a = rng.normal(size=(90, 5))
    b = 2 * a[:, ::-1] + 4
    train, query = np.arange(60), np.arange(60, 90)
    fit = RelationFits(a, a, b)
    result = fit.mappings(train, query)["rel_ridge"]
    b[80] += 200
    updated = fit.mappings(train, query)["rel_ridge"]
    assert np.allclose(result[:20], updated[:20]) and updated[20] > 30000


def test_fourier_period_and_derivative():
    x = np.array([0, 11.0, 187.0, 359.0])
    np.testing.assert_allclose(basis(x), basis(x - 360), atol=1e-12)
    eps = 1e-5
    finite = (basis(x + eps) - basis(x - eps)) / (2 * np.deg2rad(eps))
    np.testing.assert_allclose(basis(x, True), finite, atol=1e-7)
    y = basis(x, harmonics=1)
    curve = Curve.fit(x, y)
    expected = ((y[:, None] - basis(GRID) @ curve.coefficients) ** 2).sum(2) / curve.scale
    np.testing.assert_allclose(expected, curve.errors(y), atol=1e-10)
    tangent_step = (basis(x) + 0.1 * basis(x, True)) @ curve.coefficients
    full, residual = curve.known(tangent_step, x)
    assert np.all(full > 0) and np.allclose(residual, 0)


def test_shared_and_opposite_angles():
    a = np.asarray([[[1, 3, 2], [0, 2, 3]], [[0, 3, 2], [3, 1, 5]]])
    # Best shared loss 1.5, independent minima 0 and 1, hence excess 1.0.
    np.testing.assert_allclose(agreement(a), [0, 1.0])
    assert np.isclose(angular_loss(np.array([[0, 180]]), axial=True)[0], 0)
    assert np.isclose(angular_loss(np.array([[0, 180]]))[0], 2)


def test_coherent_pose_and_shuffled_layer():
    az = np.tile(np.arange(0.0, 360.0, 5.0), 2)
    groups = np.repeat([0, 1], len(az) // 2)
    refs = basis(az, harmonics=1)[:, 1:] + groups[:, None] * 4
    order = np.array([[0, 1], [0, 1]])
    x = [refs[[0, 0]], refs[[0, 0]], refs[[0, 36]]]
    result, info = scores(x, [refs] * 3, az, groups, order, np.array([0.0, 0.0]))
    assert result["curve_gap"][0] < 1e-10 and result["curve_gap"][1] > 0.5
    assert result["curve_axis_gap"][1] < 1e-9
    np.testing.assert_array_equal(info["recovered"], [[0, 0, 0], [0, 0, 180]])
    np.testing.assert_allclose(result["curve_best"] - result["curve_free"], result["curve_gap"])
