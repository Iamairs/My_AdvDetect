"""Compare the locked normal-only CSRD pair with every pair and held-out selectors."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import torch

from select_pairs import (
    VARIANTS, Bank, finish_run, load_config, prior_run, project, read_json, resolve_path, save_json, sha256_file, transform,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'r030_csrd_global_benchmark'))

from research.r029_selection_rules.audit import auc
from research.r029_selection_rules.evaluate import FAMILIES, choose, cutoff, folds, utility, write_rows
from research.r030_csrd_global_benchmark.report import measure, summarize
from score import fit_scores
from sensitive_layers_report import intervals


def collect(run, config, model, lock):
    settings = config['reference_geometry']
    budget = str(settings['budget'])
    width = settings['budget'] // 2
    prior = resolve_path(config['global_benchmark']['source_run'])
    control = resolve_path(settings['score_run'])
    inputs = read_json(prior / f'{model}_inputs.json')
    reference = read_json(control / f'{model}_layouts.json')
    if inputs != reference['source_feature_inputs']:
        raise ValueError('Archived comparators use different inputs')
    roles = ('cal17', 'normal', *inputs['conditions'])
    layout_book = reference['budgets'][budget]
    archive_lookup = {tuple(pair): i for i, pair in enumerate(layout_book['layouts']) if len(pair) == 2}
    pairs = [tuple(row['layers']) for row in lock['pairs']]
    a_pairs = [pairs.index(tuple(layout_book['layouts'][i])) for i in layout_book['auto']
               if len(layout_book['layouts'][i]) == 2]
    detector = config['detector']
    with np.load(prior / f'{model}_features.npz', allow_pickle=False) as features, np.load(
        control / f'{model}_scores.npz', allow_pickle=False,
    ) as scores:
        prediction = {role: scores[f'{role}_pred'] for role in roles}
        for role, values in prediction.items():
            np.testing.assert_array_equal(values, features[f'{role}__prediction'])
        np.testing.assert_array_equal(scores['labels'], features['test_y'])
        np.testing.assert_array_equal(scores['scenes'], features['scenes'])
        raw = {role: scores[f'{budget}_{role}'] for role in roles}
        refs = features['refs']
        flat_prediction = np.concatenate(list(prediction.values()))
        offsets = np.cumsum([len(x) for x in prediction.values()])[:-1]
        bank, query, single = {}, {}, {}

        def apply(ref, q):
            fit = Bank.fit(ref, detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)
            res, _ = fit_scores(fit, q, flat_prediction, width, config['solver_batch_size'], rescore=False)
            return res['value']

        for layer in dict.fromkeys(item for pair in pairs for item in pair):
            fit, train = project(features[f'train__{layer}'], width, max(config['selection_rules']['budgets']))
            query[layer] = np.concatenate([transform(torch.from_numpy(features[f'{r}__{layer}']), fit)[:, :width].numpy()
                                           for r in roles])
            bank[layer] = train[refs]
            single[layer] = apply(bank[layer], query[layer])
        joint, independent = [], []
        for pair in pairs:
            a, b = pair
            independent.append((single[a] + single[b]) / 2)
            if pair in archive_lookup:
                index = archive_lookup[pair]
                joint.append(np.concatenate([raw[r][index] for r in roles]))
            else:
                joint.append(apply(np.concatenate([bank[a], bank[b]], axis=2),
                                   np.concatenate([query[a], query[b]], axis=1)))
        joint, independent = np.stack(joint), np.stack(independent)
        if (joint - independent).min() < -2 * detector['gap_limit']:
            raise ValueError('Joint cost is unexpectedly lower than independent fitting')
        stored = dict(labels=scores['labels'], scenes=scores['scenes'], **{f'{r}_pred': p for r, p in prediction.items()})
        for method, values in (('joint', joint), ('independent', independent),
                               ('gap', np.maximum(joint - independent, 0))):
            stored.update({f'{method}_{r}': v for r, v in zip(roles, np.split(values, offsets, axis=1), strict=True)})
    np.savez_compressed(run / f'{model}_pair_scores.npz', **stored)
    count = sum(pair in archive_lookup for pair in pairs)
    save_json(run / f'{model}_benchmark_lock.json', dict(conditions=inputs['conditions'], a_pairs=a_pairs,
                                                       reused=count, computed=len(pairs) - count))
    print(f'{model}: reused {count} and scored {len(pairs) - count} joint pairs', flush=True)


def compare_model(run, config, model, lock):
    controls = read_json(run / f'{model}_benchmark_lock.json')
    options = config['selection_rules']
    budget = str(config['reference_geometry']['budget'])
    pairs = [row['layers'] for row in lock['pairs']]
    selected = dict(lock['selected'])
    conditions = controls['conditions']
    rows, paired, rankings, fold_locks = [], [], [], []
    with np.load(run / f'{model}_pair_scores.npz', allow_pickle=False) as data:
        labels, scenes = data['labels'], data['scenes']
        success = {k: (data['normal_pred'] == labels) & (data[f'{k}_pred'] != labels) for k in conditions}
        partitions = list(folds(labels, scenes, options))
        np.testing.assert_array_equal(np.sort(np.concatenate([item[2] for item in partitions])), np.arange(len(labels)))
        n = len(labels)
        all_hits = {k: {} for k in conditions}
        actual, gap_only = [np.zeros((len(conditions), len(pairs)), dtype=int) for _ in range(2)]
        joint = {r: data[f'joint_{r}'] for r in ('normal', 'cal17', *conditions)}
        gap = {r: data[f'gap_{r}'] for r in ('normal', 'cal17', *conditions)}
        independent = {r: data[f'independent_{r}'][selected['geometry']] for r in ('normal', 'cal17', *conditions)}
        for fold, (dev, cal, test, _) in enumerate(partitions):
            for source in FAMILIES:
                source_keys = [k for k in conditions if k.startswith(source)]
                targets = [k for k in conditions if not k.startswith(source)]
                utility_values = utility(joint['normal'][:, dev], [joint[k][:, dev[success[k][dev]]] for k in source_keys])
                choices = {**selected, 'a_pair': choose(utility_values, controls['a_pairs'], pairs, None),
                           'a_exhaustive_pair': choose(utility_values, range(len(pairs)), pairs, None)}
                fold_locks.append(dict(fold=fold, source=source, test=test.tolist(), cal=cal.tolist(), choices=choices))
                for key in targets:
                    pos = success[key][test]
                    condition_index = conditions.index(key)
                    observed = (joint[key][:, test] > cutoff(joint['normal'][:, test])[:, None]) & pos[None, :]
                    observed_gap = (gap[key][:, test] > cutoff(gap['normal'][:, test])[:, None]) & pos[None, :]
                    actual[condition_index] += observed.sum(axis=1)
                    gap_only[condition_index] += observed_gap.sum(axis=1)
                    choices_with_random = {k: [v] for k, v in choices.items()}
                    choices_with_random['random_all_pairs'] = list(range(len(pairs)))
                    main = dict(model=model, budget=budget, suite='standard', fold=fold, source=source, condition=key)
                    cache = {}

                    def record(scores):
                        clean, adv = scores['normal'][test], scores[key][test]
                        metric, matched, frozen = measure(clean, adv, scores['normal'][cal], scores['cal17'], pos)
                        np.testing.assert_allclose(metric['auroc'], auc(clean, adv[pos]), atol=1e-12, rtol=0)
                        return metric, matched, frozen

                    for method, candidates in choices_with_random.items():
                        mean_hit = all_hits[key].setdefault(method, np.zeros(n))
                        for repeat, index in enumerate(candidates):
                            if index not in cache:
                                result = record({r: v[index] for r, v in joint.items()})
                                np.testing.assert_array_equal(result[1], observed[index])
                                cache[index] = result
                            metric, hit, _ = cache[index]
                            rows.append(dict(**main, method=method, repeat=repeat, layout=index, **metric))
                            mean_hit[test] += hit / len(candidates)
                    for method, scores in (
                        ('geometry_independent', independent),
                        ('geometry_gap', {r: v[selected['geometry']] for r, v in gap.items()}),
                    ):
                        metric, hit, _ = record(scores)
                        all_hits[key].setdefault(method, np.zeros(n))[test] = hit
                        rows.append(dict(**main, method=method, repeat=0, layout=selected['geometry'], **metric))
        eligible = np.stack([success[k] for k in conditions])
        denominator = eligible.sum(axis=1)[:, None]
        hit_rates, gap_rates = (actual / denominator).mean(axis=0), (gap_only / denominator).mean(axis=0)
        for method in ('no_cka', 'unscaled', 'cka_only', 'a_pair', 'a_exhaustive_pair', 'random_all_pairs',
                       'geometry_independent', 'geometry_gap'):
            delta = np.stack([all_hits[k]['geometry'] - all_hits[k][method] for k in conditions])
            low, high = intervals(delta, eligible, scenes, options['bootstrap_repeats'], options['split_seed'])
            paired.append(dict(model=model, comparator=method, delta=(delta.sum(axis=1) / denominator[:, 0]).mean(),
                               low=low, high=high))
        for method in VARIANTS:
            rating = [row[method] for row in lock['pairs']]
            ranked = selected[method]
            spearman = lambda v: float(spearmanr(rating, v).statistic) if np.ptp(v) else None
            rankings.append(dict(model=model, rule=method, n_pairs=len(pairs), joint_rho=spearman(hit_rates),
                                 gap_rho=spearman(gap_rates), empirical_pair_percentile=float((hit_rates <= hit_rates[ranked]).mean()),
                                 min_tpr=float(hit_rates.min()), max_tpr=float(hit_rates.max())))
        pair_rows = [dict(model=model, layout=i, layers=' | '.join(pair), joint_tpr5=hit_rates[i], gap_tpr5=gap_rates[i],
                          **{key: lock['pairs'][i][key] for key in (*VARIANTS, 'cka')}) for i, pair in enumerate(pairs)]
    save_json(run / f'{model}_fold_choices.json', fold_locks)
    return rows, paired, rankings, pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    metadata = read_json(run / 'metadata.json')
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    rows, paired, ranks, all_pairs = [], [], [], []
    with threadpool_limits(limits=threads):
        for model in config['run_models']:
            path = run / f'{model}_geometry_lock.json'
            if sha256_file(path) != metadata['geometry_lock_sha256'][model]:
                raise ValueError('Clean-only selection changed after locking')
            lock = read_json(path)
            if not all((run / f'{model}_{suffix}').is_file() for suffix in ('pair_scores.npz', 'benchmark_lock.json')):
                collect(run, config, model, lock)
            a, b, c, d = compare_model(run, config, model, lock)
            rows.extend(a)
            paired.extend(b)
            ranks.extend(c)
            all_pairs.extend(d)
    by_condition, by_model, overall, _ = summarize(rows)
    tables = dict(metrics=rows, paired=paired, ranking=ranks, all_pairs=all_pairs,
                  by_condition=by_condition, by_model=by_model, overall=overall)
    for name, data in tables.items():
        write_rows(run / f'{name}.csv', data)
    finish_run(run, 'evaluation_complete', metric_rows=len(rows), benchmark_sha256=sha256_file(Path(__file__)))


if __name__ == '__main__':
    main()
