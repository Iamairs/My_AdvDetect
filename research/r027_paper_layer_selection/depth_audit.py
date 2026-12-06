"""Recompute CSRD depth-comparison metrics and scene-paired intervals."""
from __future__ import annotations

import argparse
from collections import defaultdict
from math import ceil

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from compare import load_config, read_json, resolve_path, write_csv
from sensitive_layers_report import intervals


def audit(run, model, rows, config, scene_map):
    manifest_path = resolve_path(config['baseline_runs'][model]) / 'split_manifest.json'
    scenes = np.array([scene_map[row['path']] for row in read_json(manifest_path)['test']])
    target_fpr = config['detector']['target_fpr']
    locked = read_json(run / f'{model}_locked_layouts.json')
    conditions = tuple(sorted({row['attack'] for row in rows}))
    methods = defaultdict(list)
    for row in rows:
        methods[row['method']].append(row)
    result, hits = [], {}
    with np.load(run / f'{model}_scores.npz', allow_pickle=False) as scores:
        labels = scores['labels']
        correct = labels == scores['clean_predictions']
        success = np.stack([correct & (scores[f'{condition}_predictions'] != labels)
                            for condition in conditions])
        assert len(scenes) == len(labels)
        for method, records in methods.items():
            assert len(records) == len(conditions)
            layers, width = locked['layouts'][method]
            clean, calibration = scores[f'{method}_clean'], scores[f'{method}_calibration']
            tau = np.sort(calibration)[ceil((len(calibration) + 1) * (1 - target_fpr)) - 1]
            hits[method] = np.zeros_like(success, dtype=float)
            for row in records:
                k = conditions.index(row['attack'])
                adv = scores[f'{method}_{row["attack"]}']
                positive = adv[success[k]]
                negative = clean[correct]
                expected = np.repeat([0, 1], [len(negative), len(positive)])
                all_scores = np.r_[negative, positive]
                auc = roc_auc_score(expected, all_scores)
                fpr, tpr, thresholds = roc_curve(expected, all_scores, drop_intermediate=False)
                full_auc = roc_auc_score(np.repeat([0, 1], [len(clean), len(adv)]), np.r_[clean, adv])
                hits[method][k] = (adv >= thresholds[fpr <= target_fpr][-1]) & success[k]
                keys = ('threshold', 'auroc_paper_protocol', 'auroc_all_generated', 'tpr_at_empirical_test_fpr',
                        'clean_fpr', 'tpr_on_successful_attacks')
                measured = [tau, auc, full_auc, tpr[fpr <= target_fpr].max(),
                            (clean > tau).mean(), (positive > tau).mean()]
                np.testing.assert_allclose([row[key] for key in keys], measured, atol=1e-12, rtol=0)
                np.testing.assert_allclose(hits[method][k].sum() / len(positive), measured[3])
                assert row['layers'] == ' | '.join(layers) and row['total_width'] == len(layers) * width
                assert row['num_successful_attacks'] == int(success[k].sum())
        for method, records in methods.items():
            delta = hits[method] - hits['fixed']
            lo, hi = intervals(delta, success, scenes, 1000, config['paired_bootstrap_seed'])
            tpr = hits[method].sum(axis=1) / success.sum(axis=1)
            result.append(dict(model=model, method=method, layers=records[0]['layers'],
                               total_width=records[0]['total_width'],
                               auroc=np.mean([r['auroc_paper_protocol'] for r in records]),
                               auroc_all=np.mean([r['auroc_all_generated'] for r in records]),
                               tpr5=tpr.mean(), frozen_fpr=np.mean([r['clean_fpr'] for r in records]),
                               delta_tpr5=(delta.sum(axis=1) / success.sum(axis=1)).mean(),
                               delta_tpr5_lo=lo, delta_tpr5_hi=hi,
                               **{f'tpr5_{c}': v for c, v in zip(conditions, tpr, strict=True)}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    if read_json(run / 'metadata.json')['status'] != 'complete':
        raise ValueError('Cannot audit an incomplete run')
    config = load_config(run / 'config.yaml')
    index = read_json(resolve_path(config['dataset_root']) / 'conversion_manifest.json')
    scene_map = {row['output']: row['parent_scene'] for row in index['records']}
    rows = read_json(run / 'metrics.json')
    result = []
    for name in config['run_models']:
        selected = [row for row in rows if row['model'] == name]
        result.extend(audit(run, name, selected, config, scene_map))
        print(f'{name}: verified {len(selected)} rows', flush=True)
    write_csv(run / 'overview.csv', result)


if __name__ == '__main__':
    main()
