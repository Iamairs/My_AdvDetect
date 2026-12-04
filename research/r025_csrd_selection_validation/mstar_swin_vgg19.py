"""Compare clean-only CSRD layer selection on the frozen Swin-T and VGG19 runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from deploy import fit_guarded
from ensemble import partition_calibration
from scripts.studies.sar_benchmark.evaluate_detectors import (
    empirical_tpr, load_evaluation_cache, read_json, write_csv,
)
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_swin_vgg19_auto.yaml'
FUSION = 'two_branch_max'


def score(detector, batches, slots):
    predictions, packed = detector.embed(batches)
    branches = detector.branch_scores(predictions, packed)
    return predictions, {**{name: branches[index] for name, index in slots.items()},
                         FUSION: detector.normalized(branches)}


def evaluate(name, previous, config, output):
    baseline = load_config(previous / 'config.yaml')
    manifest = read_json(previous / 'split_manifest.json')
    target_fpr = config['detector']['target_fpr']
    root, classes, train, train_labels, train_rows = read_data({**baseline, 'split': 'train'})
    _, val_classes, val, val_labels, val_rows = read_data({**baseline, 'split': 'val'})
    if (train_rows != manifest['train'] or classes != val_classes
            or sorted(manifest['selection'] + manifest['calibration'], key=lambda r: r['id']) != val_rows
            or baseline['target_fpr'] != target_fpr):
        raise ValueError('Normal data or target FPR differs from the fixed-layer comparison')
    device = choose_device(baseline['device'])
    batch_size = baseline['batch_size']
    checkpoint = resolve_path(baseline['checkpoints'][name])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    validate_classifier_dataset(payload, root)
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if model.classes != classes:
        raise ValueError('Classifier class order differs from the data')
    del payload
    detector_state = previous / name / 'detectors.pt'
    references = torch.load(detector_state, map_location='cpu', weights_only=True, mmap=True)['CSRD']['reference_ids']
    index = {r['output']: r['parent_scene'] for r in read_json(root / 'conversion_manifest.json')['records']}
    ids = {role: [r['id'] for r in manifest[role]] for role in ('selection', 'calibration')}
    scenes = {role: np.array([index[r['path']] for r in manifest[role]]) for role in ids}
    print(f'{name}: fitting from normal train and validation images only', flush=True)
    detector, proof = fit_guarded(
        model, train[:2], len(classes), train.split(batch_size), train_labels.numpy(),
        val[ids['selection']].split(batch_size), val_labels[ids['selection']].numpy(), scenes['selection'],
        val[ids['calibration']].split(batch_size), scenes['calibration'], config, device,
        apply_scale_guard=False, reference_ids=references,
    )
    slots = {branch: proof['layouts'].index(layout) for branch, layout in proof['branches'].items()}
    _, normal_scores = score(detector, val[ids['calibration']].split(batch_size), slots)
    use_fusion_holdout = len(detector.banks) > 1
    _, holdout = (partition_calibration(scenes['calibration'], config['calibration_seed']) if use_fusion_holdout
                  else (None, np.ones(len(ids['calibration']), dtype=bool)))
    calibration = {method: calibrate_threshold(values[holdout] if method == FUSION else values, target_fpr)
                   for method, values in normal_scores.items()}
    threshold = calibration[FUSION]['threshold']
    np.testing.assert_allclose(detector.threshold, float('inf') if threshold is None else threshold, atol=1e-10)
    lock_file = output / f'{name}_locked_before_cache.json'
    save_json(lock_file, dict(proof, reference_ids=references.tolist(), checkpoint_sha256=sha256_file(checkpoint),
                              split_sha256=sha256_file(previous / 'split_manifest.json'), calibration=calibration,
                              normalization_ids=np.asarray(ids['calibration'])[~holdout].tolist(),
                              fusion_calibration_ids=np.asarray(ids['calibration'])[holdout].tolist(),
                              center=None if detector.center is None else detector.center.tolist(),
                              scale=None if detector.scale is None else detector.scale.tolist()))
    print(f"{name}: choices frozen {proof['branches']}", flush=True)

    _, _, test, labels, test_rows = read_data({**baseline, 'split': 'test'})
    if test_rows != manifest['test']:
        raise ValueError('Official test split differs from the fixed-layer comparison')
    cache_groups = load_evaluation_cache(baseline, root, classes, test, labels, test_rows)[name]
    clean_pred, clean_scores = score(detector, test.split(batch_size), slots)
    fixed_rows = {(row['method'], row['attack']): row for row in read_json(previous / 'metrics.json')}
    y = labels.numpy()
    clean_correct = clean_pred == y
    rows = []
    scores = {'labels': y, 'clean_predictions': clean_pred}
    for method, values in clean_scores.items():
        scores[f'clean_{method}'] = values
        scores[f'calibration_{method}'] = normal_scores[method]
    for condition, path, expected_clean, expected_adv in cache_groups:
        print(f'{name}: scoring {condition}', flush=True)
        images = np.load(path, mmap_mode='r', allow_pickle=False)
        batches = (torch.from_numpy(images[start:start + batch_size].copy())
                   for start in range(0, len(images), batch_size))
        predictions, changed_scores = score(detector, batches, slots)
        np.testing.assert_array_equal(clean_pred, expected_clean)
        np.testing.assert_array_equal(predictions, expected_adv)
        scores[f'{condition}_predictions'] = predictions
        success = clean_correct & (predictions != y)
        for method, adv in changed_scores.items():
            clean = clean_scores[method]
            metrics = detection_metrics(clean, adv, clean_pred, predictions, y, calibration[method])
            metrics['tpr_at_empirical_test_fpr'] = empirical_tpr(clean[clean_correct], adv[success], target_fpr)
            rows.append(dict(model=name, method=method, attack=condition, **metrics))
            scores[f'{condition}_{method}'] = adv
        rows.extend(fixed_rows[method, condition] for method in ('CSRD', 'DoFA'))
    np.savez_compressed(output / f'{name}_scores.npz', **scores)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    output = create_run(config, 'mstar-csrd-swin-vgg19-auto')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(4)
    rows = []
    try:
        for name, baseline in config['baseline_runs'].items():
            rows.extend(evaluate(name, resolve_path(baseline), config, output))
            save_json(output / 'metrics.json', rows)
            fields = tuple(dict.fromkeys(key for row in rows for key in row))
            write_csv(output / 'metrics.csv', [{key: row.get(key) for key in fields} for row in rows])
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
