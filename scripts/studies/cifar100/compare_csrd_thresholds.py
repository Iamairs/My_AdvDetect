"""Compare global and predicted-class CSRD calibration on identical normal images."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from advdetect.datasets.cifar import IndexedSubset, build_data
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.comparison import FeatureView
from scripts.studies.cifar100.evaluate_detectors import SpatialCSRD, labels, native_images, read_json, write_csv


DEFAULT = 'configs/experiments/studies/cifar100/compare_csrd_thresholds.yaml'
GLOBAL = 'global_10000'
GROUPED = 'predicted_class_100_each'
ORIGINAL = 'original_global_1000'


@torch.no_grad()
def predict(view, subset, device, batch):
    ids = np.arange(len(subset))
    return np.concatenate([view(native_images(subset, ids[i:i + batch]).to(device)).argmax(1).cpu().numpy()
                           for i in range(0, len(ids), batch)])


@torch.no_grad()
def score(detector, subset, device, batch, positions=None):
    ids = np.arange(len(subset))
    positions = ids if positions is None else positions
    predictions, scores = [], []
    for start in range(0, len(ids), batch):
        first, last = np.searchsorted(positions, [start, start + batch])
        if first == last:
            continue
        images = native_images(subset, ids[start:start + batch]).to(device)
        logits, maps = detector.view.capture(images, detector.layers)
        # Keep the same classifier forward batches used to assign calibration classes.
        offsets = torch.as_tensor(positions[first:last] - start, device=device)
        prediction = logits[offsets].argmax(1).cpu()
        predictions.append(prediction.numpy())
        scores.append(detector.score(images[offsets], prediction, {key: value[offsets] for key, value in maps.items()}))
    return np.concatenate(predictions), np.concatenate(scores)


def sample_groups(predicted, count, classes, seed):
    rng = np.random.default_rng(seed)
    pool = [rng.permutation(np.flatnonzero(predicted == c)) for c in range(classes)]
    if min(map(len, pool)) < count:
        missing = {c: len(positions) for c, positions in enumerate(pool) if len(positions) < count}
        raise ValueError(f'Insufficient calibration images by predicted class: {missing}')
    return np.sort(np.concatenate([group[:count] for group in pool]))


def load_scores(path, expected_ids, expected_labels):
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['indices'], expected_ids)
        np.testing.assert_array_equal(saved['labels'], expected_labels)
        return saved['prediction'], saved['CSRD']


def roc_at_fpr(negative, positive, target):
    truth = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
    values = np.r_[negative, positive]
    fpr, tpr, _ = roc_curve(truth, values, drop_intermediate=False)
    return float(roc_auc_score(truth, values)), float(tpr[fpr <= target].max())


def evaluation_rows(model, scheme, thresholds, normal, attacks, target_fpr, class_names):
    clean_prediction, clean_scores, y = normal
    correct = clean_prediction == y
    normal_margin = clean_scores - thresholds[clean_prediction]
    predicted_count = np.bincount(clean_prediction, minlength=len(thresholds))
    alarm_count = np.bincount(clean_prediction[normal_margin > 0], minlength=len(thresholds))
    class_rows = [
        {'model': model, 'scheme': scheme, 'predicted_class_id': c, 'predicted_class': class_names[c],
         'threshold': thresholds[c], 'normal_count': int(n), 'false_alarms': int(alarm_count[c]),
         'test_fpr': float(alarm_count[c] / n) if n else None}
        for c, n in enumerate(predicted_count)
    ]
    metrics = []
    for attack, (prediction, values) in attacks.items():
        success = correct & (prediction != y)
        margin = values - thresholds[prediction]
        raw_auroc, _ = roc_at_fpr(clean_scores, values[success], target_fpr)
        offset_auc, matched_tpr = roc_at_fpr(normal_margin, margin[success], target_fpr)
        metrics.append(dict(model=model, scheme=scheme, attack=attack,
                            clean_count=len(y), success_count=int(success.sum()),
                            clean_fpr=float(np.mean(normal_margin > 0)),
                            tpr_success=float(np.mean(margin[success] > 0)),
                            tpr_all_outputs=float(np.mean(margin > 0)),
                            raw_auroc_success=raw_auroc, margin_auroc_success=offset_auc,
                            test_roc_tpr_at_target_fpr=matched_tpr))
    return metrics, class_rows


def run_model(config, data, source, source_fit, name, directory, device):
    opts, study, seed = config['evaluation'], config['threshold_study'], config['seed']
    batch, target = opts['batch_size'], opts['target_fpr']
    previous = source / name
    audit = read_json(previous / 'audit.json')
    checksum = sha256_file(Path(audit['checkpoint']))
    if checksum != audit['checkpoint_sha256']:
        raise ValueError(f'Changed classifier checkpoint: {name}')
    spec = {**config['model'], 'arch': config['training']['models'][name]['arch'], 'checkpoint': audit['checkpoint']}
    model, _ = load_classifier({'model': spec}, device)
    view = FeatureView(model, config['features'][name]).eval()
    fit_splits = read_json(previous / 'fit_splits.json')
    original_fit = np.asarray(data['fit'].indices)
    order = {value: i for i, value in enumerate(original_fit.tolist())}
    reference_indices = np.array(fit_splits['reference'])
    reference_positions = np.array([order[i] for i in reference_indices])
    csrd = SpatialCSRD(view, native_images(data['fit'], reference_positions), labels(data['fit'])[reference_positions],
                       config['features'][name]['blocks'], config['csrd'], seed, device, batch)
    expected = read_json(previous / 'fit_details.json')['csrd_reference_positions']
    np.testing.assert_array_equal(reference_positions[csrd.ids.numpy()], expected)
    np.testing.assert_array_equal(csrd.layers, audit['csrd']['layers'])
    _, old_scores = score(csrd, data['calibration'], device, batch)
    old_threshold = read_json(previous / 'thresholds.json')['CSRD']['threshold']
    np.testing.assert_allclose(calibrate_threshold(old_scores, target)['threshold'], old_threshold, rtol=0, atol=1e-8)

    excluded = np.concatenate([np.asarray(ids) for ids in fit_splits.values()])
    candidate_ids = np.setdiff1d(original_fit, excluded)
    pool = IndexedSubset(data['fit'].source, candidate_ids.tolist(), 'threshold_pool')
    candidates = predict(view, pool, device, batch)
    count, classes = study['examples_per_predicted_class'], config['model']['num_classes']
    picked = sample_groups(candidates, count, classes, study['calibration_seed'])
    calibration = IndexedSubset(pool.source, candidate_ids[picked].tolist(), 'matched_calibration')
    predicted, scores = score(csrd, pool, device, batch, picked)
    np.testing.assert_array_equal(np.bincount(predicted, minlength=classes), np.full(classes, count))
    np.testing.assert_array_equal(predicted, candidates[picked])
    thresholds = {ORIGINAL: np.full(classes, old_threshold),
                  GLOBAL: np.full(classes, calibrate_threshold(scores, target)['threshold']),
                  GROUPED: np.array([calibrate_threshold(scores[predicted == c], target)['threshold']
                                     for c in range(classes)])}
    normal_y, test_ids = labels(data['test']).numpy(), data['test'].indices
    clean_prediction, clean_scores = load_scores(previous / 'clean_scores.npz', test_ids, normal_y)
    attacks = {key: load_scores(previous / f'{key}_scores.npz', test_ids, normal_y) for key in config['attacks']}
    class_names = data['test'].source.classes
    metrics, by_class = [], []
    for scheme, limits in thresholds.items():
        rows, class_rows = evaluation_rows(name, scheme, limits, (clean_prediction, clean_scores, normal_y),
                                           attacks, target, class_names)
        metrics.extend(rows)
        by_class.extend(class_rows)
    old_rows = [r for r in metrics if r['scheme'] == ORIGINAL]
    for row in old_rows:
        reference = source_fit[name, row['attack']]
        for value, old_key in [('clean_fpr', 'clean_fpr'), ('tpr_success', 'tpr_on_successful_attacks'),
                               ('raw_auroc_success', 'auroc_successful_only')]:
            np.testing.assert_allclose(row[value], float(reference[old_key]), rtol=0, atol=1e-12)
    model_dir = directory / name
    model_dir.mkdir()
    np.savez_compressed(model_dir / 'calibration_scores.npz', dataset_ids=np.asarray(calibration.indices),
                        prediction=predicted, label=labels(calibration).numpy(), score=scores)
    save_json(model_dir / 'thresholds.json', {key: v.tolist() for key, v in thresholds.items()})
    save_json(model_dir / 'audit.json', {
        'checkpoint_sha256': checksum, 'detector_source': str(previous), 'csrd': csrd.audit,
        'sample_source': 'classifier_fit_excluding_all_detector_fit_and_selection_ids',
        'classifier_previously_trained_on_matched_pool': True,
        'candidate_count': len(pool), 'candidate_predicted_counts': np.bincount(candidates, minlength=classes).tolist(),
        'selected_predicted_counts': np.bincount(predicted, minlength=classes).tolist(),
        'detector_and_calibration_disjoint': len(np.intersect1d(excluded, calibration.indices)) == 0,
        'calibration_fpr': {key: float(np.mean(scores > limits[predicted])) for key, limits in thresholds.items()
                            if key != ORIGINAL},
    })
    print(f'{name}: {len(calibration)} calibration images, exactly {count} per predicted class', flush=True)
    return metrics, by_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    directory = create_run(config, 'csrd-class-thresholds')
    print(f'RUN_DIR={directory}', flush=True)
    try:
        torch.set_num_threads(config['cpu_threads'])
        device = choose_device(config['device'])
        data, manifest = build_data(config)
        source = resolve_path(config['threshold_study']['score_run'])
        original_split = resolve_path(config['paths']['output']) / 'splits.json'
        if (manifest != read_json(original_split) or sha256_file(original_split) != read_json(source / 'inputs.json')['splits_sha256']
                or read_json(source / 'metadata.json')['status'] != 'evaluation_complete'):
            raise ValueError('Changed dataset or incomplete source evaluation')
        old_config = load_config(source / 'config.yaml')
        for key in ('csrd', 'features', 'model', 'split', 'dataset'):
            if old_config[key] != config[key]:
                raise ValueError(f'Threshold study changes the original setting {key}')
        with (source / 'metrics.csv').open(encoding='utf-8', newline='') as handle:
            source_fit = {(r['model'], r['attack']): r for r in csv.DictReader(handle) if r['detector'] == 'CSRD'}
        metrics, by_class = [], []
        with threadpool_limits(limits=config['cpu_threads']):
            for name in config['evaluation']['models']:
                rows, grouped = run_model(config, data, source, source_fit, name, directory, device)
                metrics.extend(rows)
                by_class.extend(grouped)
                write_csv(directory / 'metrics.csv', metrics)
                write_csv(directory / 'clean_fpr_by_predicted_class.csv', by_class)
        finish_run(directory, 'evaluation_complete', metric_rows=len(metrics), class_rows=len(by_class))
    except BaseException as error:
        finish_run(directory, 'failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
