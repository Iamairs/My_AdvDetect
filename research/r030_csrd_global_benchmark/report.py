"""Validate global selection against matched random controls and additional conditions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from collect import finish_run, load_config, read_json, resolve_path, save_json, sha256_file
from advdetect.evaluation.metrics import calibrate_threshold

from research.r029_selection_rules.audit import auc
from research.r029_selection_rules.evaluate import FAMILIES, TARGET_FPR, choose, cutoff, folds, utility, write_rows


COMPARISONS = ('fixed', 'auto_three', 'auto_one', 'random_three', 'random_matched', 'random_search')


def choices(values, recipe, seed, repeats):
    auto, layouts, random = (recipe[key] for key in ('auto', 'layouts', 'random'))
    counts = Counter(len(layouts[i]) for i in auto)
    selected = choose(values, auto, layouts, None)
    size = str(len(layouts[selected]))
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(repeats):
        draw = []
        for length, count in sorted(counts.items()):
            draw += rng.choice(random[str(length)], count, replace=False).tolist()
        found.append(choose(values, draw, layouts, None))
    return dict(fixed=[recipe['fixed']], auto=[selected],
                auto_three=[choose(values, [i for i in auto if len(layouts[i]) == 3], layouts, None)],
                auto_one=[choose(values, [i for i in auto if len(layouts[i]) == 1], layouts, None)],
                random_three=random['3'], random_matched=random[size], random_search=found)


def threshold(scores):
    result = calibrate_threshold(scores, TARGET_FPR)['threshold']
    if result is None:
        raise ValueError('Calibration set is too small')
    return result


def measure(clean, changed, cal, old_cal, eligible):
    matched, frozen, old = float(cutoff(clean)), threshold(cal), threshold(old_cal)
    normal_frozen_count = int(np.count_nonzero(clean > frozen))
    n_clean, n_positive = len(clean), int(eligible.sum())
    if not n_positive:
        raise ValueError('No successful cached sample in this fold')
    target = changed[eligible]
    area = roc_auc_score(np.r_[np.zeros(n_clean), np.ones(n_positive)], np.r_[clean, target])
    area_all = roc_auc_score(np.r_[np.zeros(n_clean), np.ones(n_clean)], np.r_[clean, changed])
    recovered = (changed > matched) & eligible
    recovered_frozen = (changed > frozen) & eligible
    row = dict(n_clean=n_clean, n_positive=n_positive, auroc=area, auroc_all=area_all,
               n_hit=int(recovered.sum()), n_frozen_hit=int(recovered_frozen.sum()),
               n_fp=int((clean > matched).sum()), n_frozen_fp=normal_frozen_count,
               n_old_fp=int((clean > old).sum()), matched_threshold=matched, frozen_threshold=frozen)
    return row, recovered, recovered_frozen


def suites(standard, added):
    for family in FAMILIES:
        yield 'standard', family, [k for k in standard if k.startswith(family)], [k for k in standard if not k.startswith(family)]
    if added:
        yield 'additional', '+'.join(FAMILIES), standard, added
        yield 'additional_local', '+'.join(FAMILIES), standard, added


def replay_prior(rows, prior, model):
    path = prior / 'metrics.csv'
    with path.open(encoding='utf-8', newline='') as file:
        lookup = {(r['budget'], int(r['fold']), r['source'], r['condition'], r['method']): r
                  for r in csv.DictReader(file) if r['model'] == model and r['method'] in ('fixed_raw', 'A_reselect_raw')}
    verified = 0
    for row in rows:
        if row['suite'] != 'standard' or row['method'] not in ('auto', 'fixed'):
            continue
        name = 'A_reselect_raw' if row['method'] == 'auto' else 'fixed_raw'
        key = (row['budget'], row['fold'], row['source'], row['condition'], name)
        previous = lookup[key]
        for metric in ('auroc', 'auroc_all', 'n_hit', 'n_fp', 'n_positive', 'n_frozen_hit', 'n_frozen_fp'):
            np.testing.assert_allclose(row[metric], float(previous[metric]), rtol=0, atol=1e-9, err_msg=str(key))
        verified += 1
    return verified


def run_model(run, config, name):
    metadata = read_json(run / f'{name}_layouts.json')
    options, settings = config['selection_rules'], config['global_benchmark']
    standard = metadata['original_conditions']
    added = [k for k in metadata['conditions'] if k not in standard]
    rows, paired, roc_rows, locks = [], [], [], []
    changed_cache = {k for k, v in metadata['additional'].items() if v['prediction_differences']}
    replay = {}
    if changed_cache:
        with np.load(run / f'{name}_replay.npz', allow_pickle=False) as pack:
            replay = {key: pack[key] for key in pack.files}
    with np.load(run / f'{name}_scores.npz', allow_pickle=False) as data:
        y, scenes = data['labels'], data['scenes']
        correct = data['normal_pred'] == y
        success = {k: correct & (data[f'{k}_pred'] != y) for k in metadata['conditions']}
        success_local = {**success, **{k: correct & (replay[f'{k}_pred'] != y) for k in changed_cache}}
        masks = {k: replay[f'{k}_pred'] != data[f'{k}_pred'] for k in changed_cache}
        partitions = list(folds(y, scenes, options))
        coverage = np.bincount(np.concatenate([r[2] for r in partitions]), minlength=len(y))
        np.testing.assert_array_equal(coverage, np.ones(len(y)))
        for budget, recipe in metadata['budgets'].items():
            normal, old_cal = data[f'{budget}_normal'], data[f'{budget}_cal17']
            scored = {condition: data[f'{budget}_{condition}'] for condition in metadata['conditions']}
            scored_local = dict(scored)
            for key, changed in masks.items():
                scored_local[key] = scored[key].copy()
                scored_local[key][:, changed] = replay[f'{budget}_{key}']
            recorded_hits = {}
            for fold, (dev, cal, test, _) in enumerate(partitions):
                for suite, source, source_keys, targets in suites(standard, added):
                    developmental_positives = [scored[key][:, dev[success[key][dev]]] for key in source_keys]
                    values = utility(normal[:, dev], developmental_positives)
                    methods = choices(values, recipe, settings['random_seed'], settings['random_search_repeats'])
                    locks.append(dict(budget=budget, fold=fold, suite=suite, source=source, dev=dev.tolist(),
                                      cal=cal.tolist(), test=test.tolist(), source_conditions=source_keys,
                                      target_conditions=targets, auto_dev_utility=values[methods['auto'][0]],
                                      choices=methods))
                    for condition in targets:
                        local = suite == 'additional_local'
                        eligible = (success_local if local else success)[condition][test]
                        target = (scored_local if local else scored)[condition]
                        cached = {}
                        for method, ids in methods.items():
                            for repeat, item in enumerate(ids):
                                if item not in cached:
                                    clean, change = normal[item, test], target[item, test]
                                    cached[item] = measure(clean, change, normal[item, cal], old_cal[item], eligible)
                                    np.testing.assert_allclose(cached[item][0]['auroc'], auc(clean, change[eligible]),
                                                               rtol=0, atol=1e-12)
                                metric, hit, hit_frozen = cached[item]
                                rows.append(dict(model=name, budget=budget, fold=fold, suite=suite, source=source,
                                                 condition=condition, method=method, repeat=repeat, layout=item,
                                                 n_layers=len(recipe['layouts'][item]), **metric))
                                record = recorded_hits.setdefault((suite, condition, method),
                                                                  np.zeros((2, len(y)), dtype=np.float64))
                                record[:, test] += np.stack((hit, hit_frozen)) / len(ids)
                                if method in ('fixed', 'auto'):
                                    roc_rows.extend(roc_part(name, budget, fold, suite, condition, method,
                                                             normal[item, test], target[item, test][eligible]))
            paired.extend(contrasts(recorded_hits, name, budget, success, success_local, scenes, options))
    save_json(run / f'{name}_choices.json', locks)
    checked = replay_prior(rows, resolve_path(settings['source_run']), name)
    print(f'{name}: {checked} primary rows reproduce the preceding study', flush=True)
    return rows, paired, roc_rows


def roc_part(name, budget, fold, suite, condition, method, clean, pos):
    truth = np.r_[np.zeros(len(clean)), np.ones(len(pos))]
    fpr, tpr, _ = roc_curve(truth, np.r_[clean, pos], drop_intermediate=False)
    grid = [.0, .005, .01, .02, .05, .1, .2, .5, 1.]
    for limit in grid:
        yield dict(model=name, budget=budget, fold=fold, suite=suite, condition=condition, method=method,
                   fpr=limit, tpr=tpr[np.searchsorted(fpr, limit, side='right') - 1], n_positive=len(pos))


def contrasts(hits, model, budget, success, success_local, scenes, options):
    _, groups = np.unique(scenes, return_inverse=True)
    size = int(groups.max()) + 1
    rng = np.random.default_rng(options['split_seed'])
    draws = rng.integers(size, size=(options['bootstrap_repeats'], size))

    def counts(array):
        return np.stack([np.bincount(groups, weights=row, minlength=size) for row in array])

    for suite in dict.fromkeys(k[0] for k in hits):
        conditions = [k[1] for k in hits if k[0] == suite and k[2] == 'auto']
        labels = success_local if suite == 'additional_local' else success
        denominator = counts(np.stack([labels[key] for key in conditions]))
        boot_denominator = denominator[:, draws].sum(axis=2)
        for comparator in COMPARISONS:
            auto_values = np.stack([hits[suite, key, 'auto'] for key in conditions], axis=1)
            reference = np.stack([hits[suite, key, comparator] for key in conditions], axis=1)
            for method, (auto_hit, reference_hit) in zip(('matched', 'frozen'), zip(auto_values, reference), strict=True):
                difference = counts(auto_hit - reference_hit)
                sims = (difference[:, draws].sum(axis=2) / boot_denominator).mean(axis=0)
                lo, hi = np.quantile(sims, [.025, .975])
                yield dict(model=model, budget=budget, suite=suite, comparator=comparator, threshold=method,
                           gain=np.mean(difference.sum(axis=1) / denominator.sum(axis=1)), low=lo, high=hi)


def summarize(rows):
    units = defaultdict(list)
    keys = ('model', 'budget', 'suite', 'condition', 'method')
    for row in rows:
        units[tuple(row[key] for key in keys)].append(row)
    by_condition, repeat_rows = [], []
    for ident, data in units.items():
        by_fold = Counter(r['fold'] for r in data)
        scores = defaultdict(float)
        for r in data:
            weight = 1 / by_fold[r['fold']]
            for metric in ('n_clean', 'n_positive', 'n_hit', 'n_frozen_hit', 'n_fp', 'n_frozen_fp', 'n_old_fp'):
                scores[metric] += r[metric] * weight
            for metric in ('auroc', 'auroc_all'):
                scores[metric] += r[metric] * r['n_clean'] * weight
        clean, pos = scores['n_clean'], scores['n_positive']
        by_condition.append(dict(zip(keys, ident, strict=True), n_clean=round(clean), n_positive=round(pos),
                                 auroc=scores['auroc'] / clean, auroc_all=scores['auroc_all'] / clean,
                                 tpr5=scores['n_hit'] / pos, frozen_tpr=scores['n_frozen_hit'] / pos,
                                 frozen_fpr=scores['n_frozen_fp'] / clean, old_fpr=scores['n_old_fp'] / clean))
        if ident[-1] in ('random_three', 'random_search'):
            for rep in sorted({r['repeat'] for r in data}):
                items = [r for r in data if r['repeat'] == rep]
                repeat_rows.append(dict(zip(keys, ident, strict=True), repeat=rep,
                                        tpr5=sum(r['n_hit'] for r in items) / sum(r['n_positive'] for r in items)))
    by_model = average(by_condition, ('model', 'budget', 'suite', 'method'))
    overall = average(by_model, ('budget', 'suite', 'method'))
    by_repeat = average(repeat_rows, ('model', 'budget', 'suite', 'method', 'repeat'))
    return by_condition, by_model, overall, by_repeat


def average(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return [dict(zip(fields, keys, strict=True),
                 **{metric: np.mean([r[metric] for r in data]) for metric in data[0]
                    if metric in ('auroc', 'auroc_all', 'tpr5', 'frozen_fpr', 'frozen_tpr', 'old_fpr')})
            for keys, data in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    if read_json(run / 'metadata.json')['status'] not in ('scores_complete', 'evaluation_complete'):
        raise ValueError('Score collection is incomplete')
    rows, paired, roc = [], [], []
    for model in config['run_models']:
        values, intervals, curve = run_model(run, config, model)
        rows.extend(values)
        paired.extend(intervals)
        roc.extend(curve)
    output = dict(zip(('by_condition', 'by_model', 'overall', 'by_repeat'), summarize(rows), strict=True))
    for name, data in dict(metrics=rows, paired=paired, roc=roc, **output).items():
        write_rows(run / f'{name}.csv', data)
    sources = {file: sha256_file(Path(__file__).with_name(file)) for file in ('collect.py', 'report.py', 'replay.py')}
    finish_run(run, 'evaluation_complete', metric_rows=len(rows), analysis_sources_sha256=sources)


if __name__ == '__main__':
    main()
