"""Recover missing grid taps for frozen anchor layouts from existing MSTAR chips."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from improve_anchors import create_run, finish_run, load_config, read_json, resolve_path, save_json
from research.r028_layer_information.extract import Capture, choose_device, load_benchmark, read_data, sha256_file


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_all_spatial.yaml'


def capture_missing(run, config, model_name, previous, info_root):
    old_choices = read_json(previous / f'{model_name}_choices.json')
    info = read_json(info_root / f'{model_name}_layers.json')
    existing = set(info['anchors'].values())
    missing = sorted({tap for layers in old_choices['picks'].values() for tap in layers} - existing)
    note = dict(model=model_name, taps=missing,
                choices_sha256=sha256_file(previous / f'{model_name}_choices.json'))
    if not missing:
        return note
    device = choose_device(config['device'])
    original, baseline, manifest, checkpoint, model, val, test, labels, groups = load_benchmark(
        config, model_name, device,
    )
    root, _, train, train_y, train_rows = read_data({**baseline, 'split': 'train'})
    prior = resolve_path(config['spaced_blocks']['feature_run'])
    binding = read_json(prior / f'{model_name}_inputs.json')
    if (train_rows != manifest['train'] or sha256_file(checkpoint) != binding['checkpoint_sha256']
            or sha256_file(original / 'split_manifest.json') != binding['split_sha256']
            or sha256_file(root / 'conversion_manifest.json') != binding['dataset_sha256']
            or baseline['evaluation_cache'] != binding['evaluation_cache']):
        raise ValueError('Supplementary grid inputs differ from the frozen benchmark')
    conditions = [item[0] for item in groups]
    if conditions != info['conditions']:
        raise ValueError('Supplementary grid conditions differ from the original grid inputs')
    decoded = load_config(info_root / 'config.yaml')['information']
    capturer = Capture(model, missing, missing, decoded, device)
    batch = config['feature_batch_size']
    stored, replay = {}, {}
    calibration = val[[row['id'] for row in manifest['calibration']]]
    with np.load(prior / f'{model_name}_features.npz', allow_pickle=False) as frozen:
        np.testing.assert_array_equal(train_y, frozen['train_y'])
        np.testing.assert_array_equal(labels, frozen['test_y'])
        roles = [('train', 'train', train), ('test', 'normal', test), ('calibration', 'cal17', calibration)]
        roles.extend((k, k, np.load(path, mmap_mode='r', allow_pickle=False)) for k, path, _, _ in groups)
        for role, frozen_role, images in roles:
            features, prediction = capturer.collect(images, batch, False)
            if frozen_role != 'train':
                replay[role] = int((prediction != frozen[f'{frozen_role}__prediction']).sum())
            stored.update({f'{role}__grid__{tap}': features[f'grid__{tap}'] for tap in missing})
    np.savez(run / f'{model_name}_extra_grid.npz', **stored)
    note.update(shapes=capturer.shape, prediction_differences=replay, checkpoint_sha256=binding['checkpoint_sha256'])
    print(f'{model_name}: captured supplemental taps {missing}', flush=True)
    return note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    output = create_run(config, 'mstar-csrd-all-spatial')
    print(f'RUN_DIR={output}', flush=True)
    previous = resolve_path(config['all_spatial']['baseline_run'])
    info_root = resolve_path(config['spaced_blocks']['three_block_run'])
    if read_json(previous / 'metadata.json')['status'] != 'evaluation_complete':
        raise ValueError('Expected a complete previous experiment')
    torch.set_num_threads(config['selection_rules']['cpu_threads'])
    try:
        for model in config['baseline_runs']:
            note = capture_missing(output, config, model, previous, info_root)
            save_json(output / f'{model}_grid_inputs.json', note)
    except Exception as error:
        finish_run(output, 'failed', stage='grid_capture', error=str(error))
        raise
    finish_run(output, 'grids_complete')


if __name__ == '__main__':
    main()
