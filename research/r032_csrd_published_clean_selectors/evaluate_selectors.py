"""Re-evaluate locked published layer choices on the identical archived CSRD protocol."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from select_layers import METHODS, finish_run, load_config, read_json, resolve_path, sha256_file
from research.r031_csrd_reference_geometry.benchmark import (
    FAMILIES, auc, cutoff, folds, intervals, measure, summarize, write_rows,
)


ARCHIVED = ('random_all_pairs', 'a_pair', 'a_exhaustive_pair', 'cka_only', 'geometry')
CONTROLS = (*ARCHIVED, 'last_two')


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def numeric(row):
    raw = ('model', 'budget', 'suite', 'source', 'condition', 'method')
    counts = ('fold', 'repeat', 'layout', 'n_clean', 'n_positive', 'n_hit', 'n_frozen_hit', 'n_fp', 'n_frozen_fp', 'n_old_fp')
    return {k: v if k in raw else int(v) if k in counts else float(v) for k, v in row.items()}


def audit(row, previous, keys):
    for key in keys:
        np.testing.assert_allclose(row[key], previous[key], atol=1e-12, rtol=0, err_msg=key)


def run_model(run, config, model, archived_metrics, archived_pairs):
    settings = config['published_clean_selectors']
    previous = resolve_path(settings['pair_run'])
    locked = read_json(run / f'{model}_clean_lock.json')
    old_book = read_json(previous / f'{model}_geometry_lock.json')
    conditions = read_json(previous / f'{model}_benchmark_lock.json')['conditions']
    pairs = [row['layers'] for row in old_book['pairs']]
    selected = {key: pairs.index(pair) for key, pair in locked['pairs'].items()}
    selected['last_two'] = pairs.index(sorted(locked['layers'][-2:]))
    previous_locks = {(r['fold'], r['source']): r for r in read_json(previous / f'{model}_fold_choices.json')}
    archived_all = {(r['fold'], r['condition'], r['layout']): r for r in archived_metrics
                    if r['method'] == 'random_all_pairs'}
    rows, paired, ranks = [], [], []
    options = config['selection_rules']
    budget = str(config['reference_geometry']['budget'])
    with np.load(previous / f'{model}_pair_scores.npz', allow_pickle=False) as data:
        labels, scenes = data['labels'], data['scenes']
        normal, old_cal = data['joint_normal'], data['joint_cal17']
        successful = {k: (data['normal_pred'] == labels) & (data[f'{k}_pred'] != labels) for k in conditions}
        scores = {key: data[f'joint_{key}'] for key in conditions}
        n = len(labels)
        hit = {m: np.zeros((len(conditions), n)) for m in (*METHODS, *CONTROLS)}
        coverage = np.zeros((len(conditions), n), dtype=int)
        for fold, (_, cal, test, _) in enumerate(folds(labels, scenes, options)):
            for source in FAMILIES:
                stored = previous_locks[fold, source]
                np.testing.assert_array_equal(stored['cal'], cal)
                np.testing.assert_array_equal(stored['test'], test)
                for index, key in enumerate(conditions):
                    if key.startswith(source):
                        continue
                    coverage[index, test] += 1
                    eligible = successful[key][test]
                    observed = (scores[key][:, test] > cutoff(normal[:, test])[:, None]) & eligible[None, :]
                    hit['random_all_pairs'][index, test] = observed.mean(axis=0)
                    for control in ARCHIVED[1:]:
                        hit[control][index, test] = observed[stored['choices'][control]]
                    for method, layout in selected.items():
                        clean, changed = normal[layout, test], scores[key][layout, test]
                        values, decisions, _ = measure(clean, changed, normal[layout, cal], old_cal[layout], eligible)
                        audit(values, archived_all[fold, key, layout], values.keys())
                        np.testing.assert_allclose(values['auroc'], auc(clean, changed[eligible]), rtol=0, atol=1e-12)
                        hit[method][index, test] = decisions
                        rows.append(dict(model=model, budget=budget, suite='standard', fold=fold, source=source,
                                         condition=key, method=method, repeat=0, layout=layout, **values))
        np.testing.assert_array_equal(coverage, np.ones_like(coverage))
        success = np.stack([successful[key] for key in conditions])
        for method in METHODS:
            comparisons = (*CONTROLS, METHODS[1]) if method == METHODS[0] else CONTROLS
            for control in comparisons:
                difference = hit[method] - hit[control]
                low, high = intervals(difference, success, scenes, options['bootstrap_repeats'], options['split_seed'])
                paired.append(dict(model=model, method=method, comparator=control,
                                   delta=(difference.sum(axis=1) / success.sum(axis=1)).mean(), low=low, high=high))
    outcomes = np.array([float(r['joint_tpr5']) for r in sorted(archived_pairs, key=lambda r: int(r['layout']))])
    for method in METHODS:
        ranking = np.argsort(locked['values'][method] if method.startswith('hsv') else -np.array(locked['values'][method]),
                             kind='stable')
        positions = {locked['layers'][i]: rank for rank, i in enumerate(ranking)}
        pair_utility = [-sum(positions[layer] for layer in pair) for pair in pairs]
        actual = outcomes[selected[method]]
        ranks.append(dict(model=model, method=method, layer_a=locked['pairs'][method][0], layer_b=locked['pairs'][method][1],
                          layouts=len(pairs), layer_rank_sum_rho=float(spearmanr(pair_utility, outcomes).statistic),
                          picked_percentile=float((outcomes <= actual).mean())))
    return rows, paired, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    metadata = read_json(run / 'metadata.json')
    source = resolve_path(config['published_clean_selectors']['pair_run'])
    prior = read_json(source / 'metadata.json')
    if metadata['status'] not in ('selection_complete', 'evaluation_complete') or prior['status'] != 'evaluation_complete':
        raise ValueError('Clean locks and the reference benchmark must both be complete')
    budget = str(config['reference_geometry']['budget'])
    old_rows = [numeric(r) for r in read_rows(source / 'metrics.csv') if r['budget'] == budget and r['method'] in ARCHIVED]
    pairs = read_rows(source / 'all_pairs.csv')
    rows, paired, ranks = [], [], []
    for model in config['baseline_runs']:
        if sha256_file(run / f'{model}_clean_lock.json') != metadata['clean_lock_sha256'][model]:
            raise ValueError('Clean-label selection lock changed')
        if sha256_file(source / f'{model}_geometry_lock.json') != prior['geometry_lock_sha256'][model]:
            raise ValueError('Reference benchmark layer inventory changed')
        inputs = [r for r in old_rows if r['model'] == model]
        metrics, deltas, ranking = run_model(run, config, model, inputs, [r for r in pairs if r['model'] == model])
        rows.extend(metrics)
        paired.extend(deltas)
        ranks.extend(ranking)
        print(f'{model}: verified {len(metrics)} selected-pair records', flush=True)
    by_condition, by_model, overall, _ = summarize([*rows, *old_rows])
    tables = dict(metrics=rows, paired=paired, rank_diagnostics=ranks, by_condition=by_condition,
                  by_model=by_model, overall=overall)
    for name, data in tables.items():
        write_rows(run / f'{name}.csv', data)
    finish_run(run, 'evaluation_complete', verified_rows=len(rows), evaluation_sha256=sha256_file(Path(__file__)))


if __name__ == '__main__':
    main()
