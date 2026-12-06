"""Recount held-out results from archived scores and aggregate across conditions."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from evaluate import TARGET_FPR, write_rows
from extract import load_config, read_json, resolve_path


def auc(negative, positive):
    # Mann–Whitney U, with average ranks for ties.
    n = len(positive)
    ranks = rankdata(np.r_[positive, negative], method='average')
    return (ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative))


def audit_model(run, model, rows):
    locks = read_json(run / f'{model}_selection_locks.json')
    indexed = {(x['budget'], x['fold'], x['source']): x for x in locks}
    inputs = read_json(run / f'{model}_inputs.json')
    ranks = read_json(run / f'{model}_candidate_lock.json')['budgets']
    with np.load(run / f'{model}_evaluation.npz', allow_pickle=False) as bundle:
        n = len(bundle['labels'])
        coverage = defaultdict(lambda: np.zeros(n, dtype=int))
        previous = {}
        for row in rows:
            budget, fold, source, condition, method = [row[k] for k in ('budget', 'fold', 'source', 'condition', 'method')]
            part = indexed[budget, int(fold), source]
            dev, cal, test = (part[x] for x in ('dev', 'cal', 'test'))
            if (budget, fold, source) not in previous:
                scenes = bundle['scenes']
                groups = [set(scenes[x]) for x in (part['fit_half'], part['check_half'], cal, test)]
                assert sum(map(len, groups)) == len(set.union(*groups))
                assert sorted(part['fit_half'] + part['check_half']) == sorted(dev)
                assert sorted(dev + cal + test) == list(range(n))
                routes = part['routes']
                assert {len(route) for route in routes.values()} == {len(inputs['classes'])}
                assert all(0 <= i < len(ranks[budget]['layouts']) for route in routes.values() for i in route)
                pools = ranks[budget]['members']
                automatic = set(pools['boundary']) | set(pools['uniform'])
                assert all(set(routes[key]) <= automatic for key in
                           ('A_global', 'A_reselect_raw', 'A_single', 'B_guarded', 'B_unguarded'))
                for proxy_method, name in (('C_proxy_boundary', 'boundary'), ('C_proxy_uniform', 'uniform'),
                                           ('C_proxy_matched', 'uniform_matched')):
                    assert set(routes[proxy_method]) <= set(pools[name])
                assert all(routes['B_guarded'][g['label']] == (g['guarded'] if g['reason'] == 'changed' else routes['A_global'][0])
                           for g in part['class_gates'])
                previous[budget, fold, source] = routes['C_proxy_boundary']
            assert not condition.startswith(source)
            coverage[budget, condition, method][test] += 1
            prefix = f'{budget}_{condition}_{method}'
            clean, adv = (bundle[f'{prefix}_{key}'][test] for key in ('clean', 'adv'))
            calibration = bundle[f'{prefix}_cal'][int(fold), cal]
            historical = bundle[f'{prefix}_cal17'][int(fold)]
            eligible = ((bundle['normal_pred'][test] == bundle['labels'][test]) &
                        (bundle[f'{condition}_pred'][test] != bundle['labels'][test]))
            np.testing.assert_array_equal(eligible, bundle[f'{condition}_success'][test])
            assert all(np.all(np.isfinite(a)) for a in (clean, adv, calibration, historical))
            matched = sorted(clean)[-1 - int(len(clean) * TARGET_FPR)]
            frozen, old = [sorted(x)[int(np.ceil((len(x) + 1) * (1 - TARGET_FPR))) - 1]
                           for x in (calibration, historical)]
            for key, value in dict(n_clean=len(test), n_positive=eligible.sum(), matched_threshold=matched,
                                   cal15_threshold=frozen, cal17_threshold=old, auroc=auc(clean, adv[eligible]),
                                   auroc_all=auc(clean, adv), n_fp=(clean > matched).sum(),
                                   n_frozen_fp=(clean > frozen).sum(), n_old_fp=(clean > old).sum(),
                                   n_hit=((adv > matched) & eligible).sum(),
                                   n_frozen_hit=((adv > frozen) & eligible).sum()).items():
                np.testing.assert_allclose(float(row[key]), value, rtol=0, atol=1e-12,
                                           err_msg=f'{model}/{budget}/{fold}/{condition}/{method}/{key}')
            for name, threshold in (('matched', matched), ('frozen', frozen)):
                np.testing.assert_array_equal(bundle[f'{prefix}_{name}'][test], (adv > threshold) & eligible)
        assert all(np.all(value == 1) for value in coverage.values())
        for budget, fold, _ in previous:
            assert previous[budget, fold, 'pgd'] == previous[budget, fold, 'autoattack']


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def aggregate(rows):
    keys = ('model', 'budget', 'method', 'condition')
    condition_rows = []
    for identity, parts in grouped(rows, keys).items():
        area = lambda key: np.average([float(row[key]) for row in parts], weights=[int(row['n_clean']) for row in parts])
        count = lambda key: sum(int(row[key]) for row in parts)
        clean, positive = count('n_clean'), count('n_positive')
        condition_rows.append(dict(zip(keys, identity, strict=True), n_clean=clean, n_positive=positive,
                                   auroc=area('auroc'), auroc_all=area('auroc_all'), tpr5=count('n_hit') / positive,
                                   matched_fpr=count('n_fp') / clean, frozen_tpr=count('n_frozen_hit') / positive,
                                   frozen_fpr=count('n_frozen_fp') / clean, old_fpr=count('n_old_fp') / clean))
    keys = keys[:-1]
    model_rows = []
    for identity, parts in grouped(condition_rows, keys).items():
        model_rows.append(dict(zip(keys, identity, strict=True),
                               **{key: mean(row[key] for row in parts) for key in parts[0] if key not in (*keys, 'condition')}))
    overall = []
    keys = keys[1:]
    for identity, parts in grouped(model_rows, keys).items():
        overall.append(dict(zip(keys, identity, strict=True),
                            **{key: mean(row[key] for row in parts) for key in parts[0] if key not in (*keys, 'model')}))
    return condition_rows, model_rows, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    with (run / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for model in config['run_models']:
        model_rows = [row for row in rows if row['model'] == model]
        audit_model(run, model, model_rows)
        print(f'{model}: verified {len(model_rows)} independently recounted rows')
    for name, table in zip(('by_condition', 'by_model', 'overall'), aggregate(rows), strict=True):
        write_rows(run / f'{name}.csv', table)


if __name__ == '__main__':
    main()
