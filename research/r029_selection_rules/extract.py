"""Bind pooled candidate representations to frozen MSTAR inputs and scores."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/r027_paper_layer_selection'))

from compare import (
    choose_device, create_run, finish_run, load_benchmark, load_config, prior_run, read_data,
    read_json, resolve_path, save_json, sha256_file,
)
from discover import Point


def extract(model_name, config, output):
    device = choose_device(config['device'])
    previous, baseline, manifest, checkpoint, model, val, test, test_y, conditions = load_benchmark(
        config, model_name, device,
    )
    root, classes, train, train_y, train_ids = read_data({**baseline, 'split': 'train'})
    if train_ids != manifest['train']:
        raise ValueError('Normal fitting samples differ from the frozen benchmark')
    detected = [p for p in prior_run.discover(model, train[:2].to(device), len(classes)) if not p.pre]
    stages = baseline['features'][model_name]['stages']
    fixed = [stages[i - 1] for i in baseline['csrd']['stages']]
    names = [p.path for p in detected]
    taps = detected + [Point(p, 'fixed') for p in fixed if p not in names]
    states = previous / model_name / 'detectors.pt'
    refs = torch.load(states, map_location='cpu', weights_only=True, mmap=True)['CSRD']['reference_ids']
    expected = torch.arange(len(classes))[:, None].expand_as(refs)
    if refs.shape != (len(classes), config['detector']['reference_count']) or not torch.equal(train_y[refs], expected):
        raise ValueError('Reference identities do not belong to their stored classes')

    def read_sequence(source):
        logits, values = prior_run.capture(model, taps, source, device)
        if logits.shape[1] != len(classes) or len(values) != len(taps):
            raise ValueError('Unexpected model features')
        return logits, [item.numpy() for item in values]

    def record(role, source, expected_prediction=None):
        logits, values = read_sequence(source)
        local = logits.argmax(axis=1)
        result[f'{role}__logits'] = logits
        if expected_prediction is not None:
            result[f'{role}__prediction'] = expected_prediction
            replay[role] = int((local != expected_prediction).sum())
        result.update({f'{role}__{p.path}': x for p, x in zip(taps, values, strict=True)})
        print(f'{model_name}: collected {role} ({len(logits)} chips)', flush=True)

    images = read_json(root / 'conversion_manifest.json')
    provenance = {item['output']: item for item in images['records']}
    scenes = np.array([provenance[row['path']]['parent_scene'] for row in manifest['test']])
    if set(scenes) & {provenance[row['path']]['parent_scene'] for row in manifest['train'] + manifest['calibration']}:
        raise ValueError('A frozen test scene overlaps original fit or calibration')
    result = dict(refs=refs.numpy(), test_y=test_y, train_y=train_y.numpy(), scenes=scenes)
    replay = {}
    batch_size = config['feature_batch_size']
    cal_ids = [row['id'] for row in manifest['calibration']]
    with np.load(previous / model_name / 'clean_scores.npz', allow_pickle=False) as old:
        calibration_pred = old['calibration_predictions']
    clean_pred = conditions[0][2]
    record('train', train.split(batch_size))
    record('cal17', val[cal_ids].split(batch_size), calibration_pred)
    record('normal', test.split(batch_size), clean_pred)
    for condition, path, original, changed in conditions:
        np.testing.assert_array_equal(original, clean_pred)
        images = np.load(path, mmap_mode='r', allow_pickle=False)
        record(condition, (torch.from_numpy(images[i:i + batch_size].copy())
                           for i in range(0, len(images), batch_size)), changed)
    np.savez(output / f'{model_name}_features.npz', **result)
    save_json(output / f'{model_name}_inputs.json', dict(
        blocks=names, fixed=fixed, classes=classes, conditions=[row[0] for row in conditions],
        widths={p.path: result[f'train__{p.path}'].shape[1] for p in taps}, replay=replay,
        checkpoint_sha256=sha256_file(checkpoint), split_sha256=sha256_file(previous / 'split_manifest.json'),
        reference_state_sha256=sha256_file(states), dataset_sha256=sha256_file(root / 'conversion_manifest.json'),
        evaluation_cache=baseline['evaluation_cache'],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_csrd_selection_rules.yaml')
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    config = load_config(args.config)
    config['run_models'] = args.models or list(config['baseline_runs'])
    output = create_run(config, 'mstar-csrd-selection-rules')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(config['selection_rules']['cpu_threads'])
    try:
        for model in config['run_models']:
            extract(model, config, output)
    except BaseException as error:
        finish_run(output, 'failed', stage='extraction', error=str(error))
        raise
    finish_run(output, 'features_complete')


if __name__ == '__main__':
    main()
