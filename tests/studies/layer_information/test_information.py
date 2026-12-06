from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'research/r028_layer_information'))

from complement import designs, paired_counts
from extract import spatial_basis
from pose_ablation import orthogonal_complement
from probe import angle_error, circle, shuffled_grid


class LayerInformationTests(unittest.TestCase):
    def test_circular_and_axial_errors_wrap(self):
        np.testing.assert_allclose(angle_error(circle(np.array([359, 1])), np.array([1, 359])), [2., 2.])
        np.testing.assert_allclose(angle_error(circle(np.array([179]), 2), np.array([1]), 2), [2.])

    def test_space_shuffle_preserves_position_free_statistics_per_channel(self):
        data = np.arange(48).reshape(2, 24)
        shuffled = shuffled_grid(data, 8, 2).reshape(2, 6, 4)
        np.testing.assert_array_equal(np.sort(shuffled, axis=2), data.reshape(2, 6, 4))
        np.testing.assert_array_equal(shuffled, shuffled_grid(data, 8, 2).reshape(2, 6, 4))

    def test_original_map_basis_has_orthonormal_spatial_modes(self):
        basis = spatial_basis(8, 4, 4, torch.device('cpu'))
        torch.testing.assert_close(basis.T @ basis, torch.eye(16), atol=1e-6, rtol=1e-6)

    def test_feature_reassignment_matches_budget_and_counts_are_disjoint(self):
        layouts = designs(dict(early='one', middle='two', late='three'), ['one', 'two', 'three'],
                          dict(controlled_budget=60, reference_budget=96))
        for key, taps in layouts.items():
            self.assertEqual(sum(tap[2] for tap in taps), int(key.split('_')[-1]))
        rescued, lost = paired_counts(np.array([True, False, False, True]),
                                      np.array([False, True, True, True]), np.array([True, True, False, True]))
        np.testing.assert_array_equal(rescued, [False, True, False, False])
        np.testing.assert_array_equal(lost, [True, False, False, False])

    def test_pose_projection_removes_only_the_requested_subspace(self):
        rng = np.random.default_rng(8)
        directions = rng.normal(size=(22, 2))
        orthogonal = orthogonal_complement(directions)
        self.assertEqual(orthogonal.shape, (22, 20))
        np.testing.assert_allclose(directions.T @ orthogonal, np.zeros((2, 20)), atol=1e-6)
        np.testing.assert_allclose(orthogonal.T @ orthogonal, np.eye(20), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
