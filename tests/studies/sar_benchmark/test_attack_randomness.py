"""Attack-entry regression checks; mock generation is not an attack benchmark."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from research.r015_sar_benchmark.experiment import attack_cache, generate_attack


class AttackRandomnessTest(unittest.TestCase):
    def test_autoattack_forwards_and_records_each_batch_seed(self):
        config = {'seed': 71, 'attack': {'batch_size': 2}}
        images = torch.full((3, 1, 2, 2), .5)
        labels = torch.tensor([0, 1, 0])
        name = 'autoattack_8px'
        expected = [71 + sum(map(ord, name)) + start for start in [0, 2]]
        with patch('torchattacks.AutoAttack') as factory:
            factory.return_value.side_effect = lambda x, y: x.clone()
            result = generate_attack(nn.Identity(), images, labels, config, name, torch.device('cpu'))
        self.assertEqual([c.kwargs['seed'] for c in factory.call_args_list], expected)
        self.assertEqual(result['autoattack_seed_policy'], 'master_seed_plus_name_codepoints_plus_batch_start')
        self.assertEqual(result['autoattack_batch_seeds'], [
            {'start': 0, 'end': 2, 'seed': expected[0]},
            {'start': 2, 'end': 3, 'seed': expected[1]},
        ])
        torch.testing.assert_close(result['images'], images)

    def test_legacy_autoattack_requires_explicit_config_opt_in(self):
        images = torch.full((3, 1, 2, 2), .5)
        labels = torch.tensor([0, 1, 0])
        ids = torch.tensor([13, 17, 21])
        model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2)).eval()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            legacy = directory / 'legacy.pt'
            torch.save({'ids': ids, 'labels': labels, 'originals': images,
                        'clean_logits': model(images).detach(), 'adversarial': images.clone()}, legacy)
            config = {'seed': 71, 'attack': {'batch_size': 2, 'legacy_autoattack': str(legacy)}}
            with patch('torchattacks.AutoAttack') as factory:
                factory.return_value.side_effect = lambda x, y: x.clone()
                result = attack_cache(model, images, labels, ids, config, directory / 'new',
                                      'autoattack_8px', torch.device('cpu'), {'sha256': 'test'}, allow_legacy=True)
            self.assertEqual(factory.call_count, 2)
            self.assertNotIn('legacy_cache', result)
            self.assertIn('autoattack_batch_seeds', result)


if __name__ == '__main__':
    unittest.main()
