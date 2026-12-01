"""Audit source identities and explicitly distinguish SOC from unseen-target testing."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from advdetect.utils.artifacts import save_json
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.core import load_data


def audit(config, directory):
    data, sources, manifest = load_data(config)
    converted = json.loads((resolve_path(config['dataset']['root']) / 'conversion_manifest.json').read_text(encoding='utf-8'))
    records = converted['records']
    for field in ('source', 'output'):
        values = [r[field].replace('\\', '/').casefold() for r in records]
        if len(values) != len(set(values)):
            raise AssertionError('Repeated conversion identity: ' + field)
    namespaces = {'fit': 'train', 'supervised_fit': 'train', 'development': 'val',
                  'source_calibration': 'val', 'target_calibration': 'test', 'evaluation': 'test'}
    identities = {
        role: {(namespaces[role], int(i)) for i in indices}
        for role, indices in manifest['ids'].items()
    }
    intersections = []
    for left, right in itertools.combinations(identities, 2):
        overlap = identities[left] & identities[right]
        intended = {left, right} == {'fit', 'supervised_fit'}
        if overlap and not intended:
            raise AssertionError('Unexpected role overlap: ' + left + ' / ' + right)
        intersections.append({'left': left, 'right': right, 'count': len(overlap),
                              'intended_supervised_subset': intended})
    split_rows = {s: [r for r in records if r['model_split'] == s] for s in sources}
    grouping = {}
    for key in ('parent_scene', 'target_serial'):
        groups = {s: {(r['class'], r.get(key, 'unknown')) for r in rows if r.get(key, 'unknown') != 'unknown'}
                  for s, rows in split_rows.items()}
        grouping[key] = [
            {'left': left, 'right': right, 'shared_groups': sorted([list(v) for v in groups[left] & groups[right]])}
            for left, right in itertools.combinations(groups, 2)
        ]
    output = {
        'conversion_sources_unique': True,
        'conversion_outputs_unique': True,
        'role_identity_namespace': 'split plus local ImageFolder index; local integers alone are not global identities',
        'role_intersections': intersections,
        'depression_counts': {s: dict(Counter(r['depression_degrees'] for r in rows)) for s, rows in split_rows.items()},
        'acquisition_group_overlaps': grouping,
        'gray_mapping_fit_scope': converted['display_range_fit_scope'],
        'interpretation': 'SOC protocol with shared target serials is not an unseen-vehicle protocol; 17degree random train/val is not grouped by serial or aspect. No identical-file/role leakage does not establish acquisition independence.',
        'known_selection_reuse': manifest['classifier_selection_overlap'],
        'known_target_reuse': manifest['roles']['evaluation'],
    }
    save_json(directory / 'data_role_identity_audit.json', output)
    print('DATA_ROLE_AUDIT=' + str(directory / 'data_role_identity_audit.json'), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiments/studies/sar_benchmark/mstar_resnet18.yaml')
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    audit(load_config(args.config), resolve_path(args.run_dir))


if __name__ == '__main__':
    main()
