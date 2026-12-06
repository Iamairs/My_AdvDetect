from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'research/r027_paper_layer_selection'))

from compare import channel_first, layer_ranking, paired_channels
from depth_study import layouts


class PaperLayerSelectionTests(unittest.TestCase):
    def test_depth_control_matches_feature_budget(self):
        candidates = list(range(8))
        design = layouts(candidates, [3, 5, 7], dict(width_per_layer=32, controlled_total_width=96))
        self.assertEqual(design['early_three'], ([0, 1, 2], 32))
        self.assertEqual(design['middle_three'], ([2, 3, 4], 32))
        self.assertEqual(design['late_three'], ([5, 6, 7], 32))
        self.assertEqual(design['late_skip_last'], ([4, 5, 6], 32))
        for key, (layers, width) in design.items():
            if not key.endswith('equal_per_layer'):
                self.assertEqual(len(layers) * width, 96)

    def test_channel_criteria_capture_different_changes(self):
        clean = torch.tensor([[[0., 3.], [1., 1.]]])
        changed = torch.tensor([[[3., 0.], [0., 4.]]])
        sns, ddap = paired_channels(clean, changed)
        torch.testing.assert_close(sns, torch.tensor([[3., 2.]]))
        torch.testing.assert_close(ddap, torch.tensor([[0., 3.]]))

    def test_transformer_excludes_prefix_tokens(self):
        features = torch.arange(12).view(1, 4, 3)
        result = channel_first(features, prefix=1, channels_last=False)
        torch.testing.assert_close(result, features[:, 1:].transpose(1, 2))

    def test_target_family_held_out_scenes_and_failures_cannot_change_selection(self):
        evidence = {'SNS_channel': {
            'selected': {'source': np.array([[3., 1.], [0., 0.], [0., 0.]]),
                         'target': np.zeros((3, 2))},
            'excluded': {'source': np.array([[2., 1.], [100., 100.], [100., 100.]]),
                         'target': np.ones((3, 2)) * 100},
        }}
        pairs = {'source': np.array([True, False, True]), 'target': np.ones(3, dtype=bool)}
        method, layout, _, stats = next(layer_ranking(np.array([0, 1]), ('source',), pairs, evidence, .5, 1))
        self.assertEqual(method, 'SNS_channel')
        self.assertEqual(layout, ('selected',))
        np.testing.assert_array_equal(stats['SNS_channel_excluded'], [2., 1.])


if __name__ == '__main__':
    unittest.main()
