"""Rebuild the cross-fitted selection comparison from archived scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
from math import ceil

import numpy as np
from sklearn.metrics import roc_curve

from compare import calibrate_threshold, load_config, read_json, resolve_path, summarize, write_csv
from sensitive_layers_report import intervals


def verify_choices(choices, archived, scenes, fraction, count):
    result = {}
    coverage = defaultdict(lambda: np.zeros(len(scenes), dtype=int))
    for choice in choices:
        ids = choice['evaluation_ids']
        if len(ids) + len(choice['development_ids']) != len(scenes):
            raise ValueError('Incorrect fold size')
        if set(scenes[ids]) & set(scenes[choice['development_ids']]):
            raise ValueError('Overlapping evaluation/development scenes')
        if {x.split('_')[0] for x in choice['source']} & {x.split('_')[0] for x in choice['target']}:
            raise ValueError('Overlapping source and target attack families')
        for condition in choice['target']:
            coverage[condition][ids] += 1
        family = choice['source'][0].split('_')[0]
        key = (choice['fold'], family)
        result[key] = choice
        for method in ('SNS_channel', 'DDAP_channel'):
            relevant = [row for row in choice['ranking'] if row['method'] == method]
            ranking = {}
            for entry in relevant:
                path = entry['layer']
                values = archived[f'{choice["fold"]}_{family}_{method}_{path}']
                top = np.argsort(-values, kind='stable')[:ceil(fraction * len(values))]
                np.testing.assert_array_equal(top, entry['top_channels'])
                ranking[path] = float(np.mean(values[top]))
                np.testing.assert_allclose(ranking[path], entry['score'], atol=1e-12, rtol=0)
            reconstructed = sorted(ranking, key=lambda name: (-ranking[name], name))[:count]
            selected = next(row['paths'] for row in choice['layouts'] if row['method'] == method)
            assert reconstructed == selected
    if any(not np.all(counts == 1) for counts in coverage.values()):
        raise ValueError('A held-out condition did not cover each sample exactly once')
    return result, tuple(sorted(coverage))


def fraction_check(name, choices, archived, candidates, count):
    rows = []
    for (fold, family), choice in choices.items():
        by_method = {row['method']: row['paths'] for row in choice['layouts'] if row['seed'] == -1}
        for method in ('SNS_channel', 'DDAP_channel'):
            values = {layer: archived[f'{fold}_{family}_{method}_{layer}'] for layer in candidates}
            scores = {layer: float(np.sort(array)[-ceil(.1 * len(array)):].mean())
                      for layer, array in values.items()}
            at_ten = sorted(scores, key=lambda layer: (-scores[layer], layer))[:count]
            layout = by_method[method]
            rows.append(dict(model=name, method=method, fold=fold, source_family=family,
                             same_at_ten_percent=set(at_ten) == set(layout),
                             same_as_last_blocks=set(layout) == set(by_method['last_blocks']),
                             same_as_fixed=set(layout) == set(by_method['fixed']),
                             layers_at_ten_percent=' | '.join(at_ten), evaluated_layers=' | '.join(layout)))
    return rows


def audit_model(path, name, rows, config):
    target = config['detector']['target_fpr']
    settings = config['layer_selection']
    locked = read_json(path / f'{name}_locked_layouts.json')
    with (np.load(path / f'{name}_scores.npz', allow_pickle=False) as scores,
          np.load(path / f'{name}_channel_statistics.npz', allow_pickle=False) as shifts):
        scenes, labels = scores['scenes'], scores['labels']
        clean_pred = scores['clean_predictions']
        correct = clean_pred == labels
        choices, conditions = verify_choices(locked['choices'], shifts, scenes,
                                             settings['sensitive_channel_fraction'], settings['layers'])
        fractions = fraction_check(name, choices, shifts, locked['candidates'], settings['layers'])
        success = np.stack([correct & (scores[f'{cond}_predictions'] != labels) for cond in conditions])
        hits = defaultdict(lambda: np.zeros_like(success, dtype=float))
        coverage = defaultdict(lambda: np.zeros_like(success, dtype=int))
        aggregates = defaultdict(list)
        for row in rows:
            method, attack, key = row['method'], row['attack'], row['score_key']
            choice = choices[row['fold'], row['source_family']]
            test = np.asarray(choice['evaluation_ids'])
            k = conditions.index(attack)
            layout = next(x['paths'] for x in choice['layouts']
                          if x['method'] == method and x['seed'] == row['layout_seed'])
            if row['layers'] != ' | '.join(layout) or attack not in choice['target']:
                raise ValueError('Evaluation row disagrees with its frozen choice')
            clean, altered = scores[f'{key}_clean'][test], scores[f'{key}_{attack}'][test]
            calibration = calibrate_threshold(scores[f'{key}_calibration'], target)
            fresh = summarize(name, method, attack, clean, altered, clean_pred[test],
                              scores[f'{attack}_predictions'][test], labels[test], calibration)
            metrics = ('auroc_paper_protocol', 'auroc_all_generated', 'clean_fpr',
                       'tpr_on_successful_attacks', 'tpr_at_empirical_test_fpr')
            np.testing.assert_allclose([row[m] for m in metrics], [fresh[m] for m in metrics], atol=1e-12, rtol=0)
            negative, positive = clean[correct[test]], altered[success[k, test]]
            fpr, _, cut = roc_curve(np.repeat([0, 1], [len(negative), len(positive)]),
                                    np.r_[negative, positive], drop_intermediate=False)
            detected = (altered >= cut[fpr <= target][-1]) & success[k, test]
            np.testing.assert_allclose(detected.sum() / len(positive), row['tpr_at_empirical_test_fpr'])
            hits[method][k, test] += detected
            coverage[method][k, test] += 1
            aggregates[method].append(row)

        summary = []
        for method, values in aggregates.items():
            expected = len(settings['layout_seeds']) if method in ('random_blocks', 'LR_official') else 1
            if not np.all(coverage[method] == expected):
                raise ValueError(f'Incorrect observation counts for {method}')
            averaged_hits = hits[method] / expected
            diff = averaged_hits - hits['fixed']
            bounds = intervals(diff, success, scenes, 1000, config['paired_bootstrap_seed'])
            per_condition = (averaged_hits.sum(axis=1) / success.sum(axis=1)).tolist()
            summary.append(dict(
                model=name, method=method, n_rows=len(values),
                auroc=float(np.mean([row['auroc_paper_protocol'] for row in values])),
                auroc_all=float(np.mean([row['auroc_all_generated'] for row in values])),
                tpr5=float(np.mean(per_condition)),
                frozen_fpr=float(np.mean([row['clean_fpr'] for row in values])),
                frozen_tpr=float(np.mean([row['tpr_on_successful_attacks'] for row in values])),
                delta_tpr5_lo=float(bounds[0]), delta_tpr5_hi=float(bounds[1]),
                **{f'tpr5_{key}': val for key, val in zip(conditions, per_condition, strict=True)},
            ))
    return summary, fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    path = resolve_path(args.run)
    if read_json(path / 'metadata.json')['status'] != 'complete':
        raise ValueError('The requested run is incomplete')
    config = load_config(path / 'config.yaml')
    rows = read_json(path / 'metrics.json')
    overview, fractions = [], []
    for name in config['run_models']:
        selected = [row for row in rows if row['model'] == name]
        measured, choices = audit_model(path, name, selected, config)
        overview.extend(measured)
        fractions.extend(choices)
        print(f'{name}: verified {len(selected)} rows', flush=True)
    write_csv(path / 'overview.csv', overview)
    write_csv(path / 'fraction_and_depth_control.csv', fractions)


if __name__ == '__main__':
    main()
