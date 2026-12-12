"""Audit clean classification errors and the reference-class effect in frozen CSRD."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from advdetect.datasets.cifar import build_data
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.comparison import FeatureView
from scripts.studies.cifar100.compare_csrd_thresholds import load_scores
from scripts.studies.cifar100.evaluate_detectors import SpatialCSRD, labels, native_images, read_json, write_csv


DEFAULT = 'configs/experiments/studies/cifar100/audit_csrd_classifier.yaml'


def auc(normal, attacked):
    y = np.r_[np.zeros(len(normal)), np.ones(len(attacked))]
    return float(roc_auc_score(y, np.r_[normal, attacked]))


@torch.no_grad()
def replay_reference_class(config, source, data, name, predicted, truth, cached, device):
    audit = read_json(source / 'audit.json')
    checkpoint = Path(audit['checkpoint'])
    if sha256_file(checkpoint) != audit['checkpoint_sha256']:
        raise ValueError(f'Classifier checkpoint changed for {name}')
    cfg = {**config['model'], 'arch': config['training']['models'][name]['arch'], 'checkpoint': str(checkpoint)}
    model, _ = load_classifier({'model': cfg}, device)
    feature_cfg = config['features'][name]
    view = FeatureView(model, feature_cfg).eval()
    ids = read_json(source / 'fit_splits.json')['reference']
    positions = {index: i for i, index in enumerate(data['fit'].indices)}
    refs = np.array([positions[index] for index in ids])
    batch = config['evaluation']['batch_size']
    detector = SpatialCSRD(view, native_images(data['fit'], refs), labels(data['fit'])[refs],
                           feature_cfg['blocks'], config['csrd'], config['seed'], device, batch)
    fitted = read_json(source / 'fit_details.json')['csrd_reference_positions']
    np.testing.assert_array_equal(refs[detector.ids.numpy()], fitted)
    np.testing.assert_array_equal(detector.layers, audit['csrd']['layers'])

    base, changed = [], []
    for start in range(0, len(truth), batch):
        positions = np.arange(start, min(start + batch, len(truth)))
        wrong = predicted[positions] != truth[positions]
        if not wrong.any():
            continue
        images = native_images(data['test'], positions).to(device)
        _, maps = view.capture(images, detector.layers)
        offsets = torch.as_tensor(np.flatnonzero(wrong), device=device)
        x = images[offsets]
        selected = {key: value[offsets] for key, value in maps.items()}
        rows = positions[wrong]
        base.append(detector.score(x, torch.from_numpy(predicted[rows]), selected))
        changed.append(detector.score(x, torch.from_numpy(truth[rows]), selected))
    replay, oracle = np.concatenate(base), np.concatenate(changed)
    raw = cached[predicted != truth]
    np.testing.assert_allclose(replay, raw, atol=config['classifier_audit']['score_replay_atol'], rtol=0)
    return oracle, float(np.max(np.abs(replay - raw))), detector.audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    out = create_run(config, 'csrd-classifier-audit')
    print(f'RUN_DIR={out}', flush=True)
    try:
        torch.set_num_threads(config['cpu_threads'])
        device = choose_device(config['device'])
        data, manifest = build_data(config)
        source = resolve_path(config['threshold_study']['score_run'])
        train_split = resolve_path(config['paths']['output']) / 'splits.json'
        if (manifest != read_json(train_split)
                or sha256_file(train_split) != read_json(source / 'inputs.json')['splits_sha256']
                or read_json(source / 'metadata.json')['status'] != 'evaluation_complete'):
            raise ValueError('Dataset identity or source run status differs')
        original = load_config(source / 'config.yaml')
        for key in ('csrd', 'features', 'dataset', 'model', 'split'):
            if config[key] != original[key]:
                raise ValueError(f'Changed score construction at {key}')
        names = config['evaluation']['models']
        y, ids = labels(data['test']).numpy(), np.array(data['test'].indices)
        normal = {m: load_scores(source / m / 'clean_scores.npz', ids, y) for m in names}
        attacks = {(m, a): load_scores(source / m / f'{a}_scores.npz', ids, y)
                   for m in names for a in config['attacks']}
        shared_ok = np.logical_and.reduce([normal[m][0] == y for m in names])
        shared_success = {
            a: shared_ok & np.logical_and.reduce([attacks[m, a][0] != y for m in names])
            for a in config['attacks']
        }
        save_json(out / 'inputs.json', {'source': str(source), 'source_metrics_sha256': sha256_file(source / 'metrics.csv'),
                  'script_sha256': sha256_file(Path(__file__)), 'all_models_clean_correct': int(shared_ok.sum()),
                  'all_models_attack_success': {a: int(mask.sum()) for a, mask in shared_success.items()}})
        rows, summaries = [], []
        with threadpool_limits(limits=config['cpu_threads']):
            for name in names:
                predicted, clean = normal[name]
                correct = predicted == y
                tau = read_json(source / name / 'thresholds.json')['CSRD']['threshold']
                oracle, max_error, qp = replay_reference_class(
                    config, source / name, data, name, predicted, y, clean, device)
                oracle_normal = clean.copy()
                oracle_normal[~correct] = oracle
                normal_hits, true_hits = clean[~correct] > tau, oracle > tau
                np.savez_compressed(out / f'{name}_clean_reference_probe.npz', indices=ids[~correct],
                                    label=y[~correct], prediction=predicted[~correct],
                                    predicted_bank_score=clean[~correct], true_bank_score=oracle)
                summaries.append({
                    'model': name, 'accuracy': float(correct.mean()), 'clean_fpr': float(np.mean(clean > tau)),
                    'correct_clean_fpr': float(np.mean(clean[correct] > tau)),
                    'wrong_clean_fpr': float(normal_hits.mean()),
                    'wrong_clean_fpr_true_bank': float(true_hits.mean()),
                    'all_clean_fpr_with_true_bank': float(np.mean(oracle_normal > tau)),
                    'wrong_alarm_rescued': int((normal_hits & ~true_hits).sum()),
                    'wrong_alarm_added': int((~normal_hits & true_hits).sum()),
                    'wrong_score_decreased': float(np.mean(oracle < clean[~correct])),
                    'wrong_share_of_alarms': float(normal_hits.sum() / (clean > tau).sum()),
                    'max_baseline_replay_difference': max_error,
                })
                save_json(out / f'{name}_oracle_audit.json', qp)
                for attack in config['attacks']:
                    classification, changed = attacks[name, attack]
                    success = correct & (classification != y)
                    overall = auc(clean, changed[success])
                    normal_correct = auc(clean[correct], changed[success])
                    normal_wrong = auc(clean[~correct], changed[success])
                    np.testing.assert_allclose(overall, correct.mean() * normal_correct + (~correct).mean() * normal_wrong)
                    rows.append({'model': name, 'attack': attack, 'attack_success_count': int(success.sum()),
                                 'auroc_all_clean': overall, 'auroc_correct_clean': normal_correct,
                                 'auroc_wrong_clean': normal_wrong,
                                 'auroc_matched': auc(clean[shared_ok], changed[shared_success[attack]]),
                                 'auroc_oracle_clean_only': auc(oracle_normal, changed[success])})
                write_csv(out / 'normal_groups.csv', summaries)
                write_csv(out / 'attack_metrics.csv', rows)
                print(f'{name}: audited {int((~correct).sum())} clean misclassifications', flush=True)
        finish_run(out, 'evaluation_complete', rows=len(rows))
    except BaseException as error:
        finish_run(out, 'failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
