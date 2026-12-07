"""Compare equally spaced CSRD blocks under equal total and per-block dimensions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'r031_csrd_reference_geometry'))

from select_pairs import Bank, create_run, finish_run, load_config, prior_run, read_json, resolve_path, save_json, transform
from research.r031_csrd_reference_geometry.benchmark import auc, folds, intervals, measure, summarize, write_rows
from score import fit_scores, fit_transform


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_spaced_blocks.yaml'


def positions(block_count, count):
    if not 2 <= count <= block_count:
        raise ValueError('Not enough distinct blocks')
    # Include both endpoints. Round ties toward the earlier block.
    spans = [divmod(i * (block_count - 1), count - 1) for i in range(count)]
    return [j + int(2 * rest > count - 1) for j, rest in spans]


def widths_for(total, count):
    width, remainder = divmod(total, count)
    if not width:
        raise ValueError('Total dimension is smaller than the block count')
    widths = [width] * count
    order = sorted(range(count), key=lambda i: (abs(2 * i - count + 1), i))
    for i in order[:remainder]:
        widths[i] += 1
    return widths


def collect_points(run, config, model, old, scenes):
    params = config['spaced_blocks']
    prior = resolve_path(params['feature_run'])
    inputs = read_json(prior / f'{model}_inputs.json')
    anchors = read_json(old / f'{model}_layers.json')
    conditions = inputs['conditions']
    if conditions != anchors['conditions']:
        raise ValueError('Old anchor scores have different conditions')
    layouts = {k: [inputs['blocks'][i] for i in positions(len(inputs['blocks']), k)] for k in params['counts']}
    if layouts[3] != [anchors['anchors'][k] for k in ('early', 'middle', 'late')]:
        raise ValueError('The equal spacing rule changed the existing three-block control')
    standard = [('equal_total', budget, count, widths_for(budget, count))
                for budget in params['budgets'] for count in params['counts']]
    width = params['per_block_width']
    equal = [('equal_per_block', width * count, count, [width] * count) for count in params['counts']]
    roles = ('cal17', 'normal', *conditions)
    points, locks = {}, []
    with np.load(prior / f'{model}_features.npz', allow_pickle=False) as data, np.load(
        old / f'{model}_detection_scores.npz', allow_pickle=False,
    ) as control:
        reference = data['refs']
        labels = data['test_y']
        np.testing.assert_array_equal(data['scenes'], scenes)
        np.testing.assert_array_equal(labels, control['labels'])
        prediction = [data[f'{r}__prediction'] for r in roles]
        np.testing.assert_array_equal(np.stack(prediction[1:]), control['predictions'])
        possible = np.stack([(prediction[1] == labels) & (pred != labels) for pred in prediction[2:]])
        np.testing.assert_array_equal(possible, control['eligible'])
        flattened = np.concatenate(prediction)
        offsets = np.cumsum([len(x) for x in prediction])[:-1]
        bases, query = {}, {}
        for tap in dict.fromkeys(layer for keys in layouts.values() for layer in keys):
            fitted = fit_transform(torch.from_numpy(data[f'train__{tap}']), max(config['selection_rules']['budgets']))
            bases[tap] = transform(torch.from_numpy(data[f'train__{tap}']), fitted).numpy()[reference]
            query[tap] = np.concatenate([transform(torch.from_numpy(data[f'{r}__{tap}']), fitted).numpy()
                                         for r in roles])
        computed = {}
        detector = config['detector']
        for suite, total, count, dims in (*standard, *equal):
            result_key = (total, count)
            if result_key not in computed:
                if count == 3:
                    name = f'joint_{total}'
                    computed[result_key] = np.concatenate([control[f'{name}_calibration'], *control[f'{name}_scores']])
                else:
                    layers = layouts[count]
                    if any(bases[layer].shape[-1] < dim for layer, dim in zip(layers, dims, strict=True)):
                        raise ValueError('Layer width exceeds the number of PCA coordinates')
                    # Undo the 20-vs-19 feature weighting for the 96-dimensional five-block test.
                    scale = np.sqrt(total / (count * np.array(dims)))
                    refs = np.concatenate([bases[layer][:, :, :dim] * factor for layer, dim, factor in
                                           zip(layers, dims, scale, strict=True)], axis=2)
                    samples = np.concatenate([query[layer][:, :dim] * factor for layer, dim, factor in
                                              zip(layers, dims, scale, strict=True)], axis=1)
                    bank = Bank.fit(refs, detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)
                    raw, _ = fit_scores(bank, samples, flattened, dims[0], config['solver_batch_size'], rescore=False)
                    computed[result_key] = raw['value']
            method = f'blocks_{count}'
            lock = dict(model=model, suite=suite, budget=str(total), method=method, layers=layouts[count], widths=dims)
            locks.append(lock)
            points[suite, str(total), method] = dict(zip(roles, np.split(computed[result_key], offsets), strict=True))
        archive = {f'{suite}_{budget}_{method}_{role}': values for (suite, budget, method), data in points.items()
                   for role, values in data.items()}
        np.savez_compressed(run / f'{model}_scores.npz', **archive)
    save_json(run / f'{model}_layouts.json', locks)
    return points, labels, possible, conditions


def review(model, config, scenes, points, labels, possible, conditions):
    options = config['selection_rules']
    rows, differences = [], []
    choices = list(folds(labels, scenes, options))
    np.testing.assert_array_equal(np.sort(np.concatenate([part[2] for part in choices])), np.arange(len(labels)))
    hit = {}
    for (suite, budget, method), scores in points.items():
        decisions = np.zeros_like(possible)
        for fold, (_, cal, test, _) in enumerate(choices):
            clean = scores['normal'][test]
            for index, condition in enumerate(conditions):
                eligible = possible[index, test]
                changed = scores[condition][test]
                metrics, detected, _ = measure(clean, changed, scores['normal'][cal], scores['cal17'], eligible)
                np.testing.assert_allclose(metrics['auroc'], auc(clean, changed[eligible]), rtol=0, atol=1e-12)
                decisions[index, test] = detected
                rows.append(dict(model=model, budget=budget, suite=suite, method=method, condition=condition,
                                 fold=fold, repeat=0, **metrics))
        hit[suite, budget, method] = decisions
    for (suite, budget, method), found in hit.items():
        if suite != 'equal_total' or method == 'blocks_3':
            continue
        comparators = ('blocks_3',) if method == 'blocks_4' else ('blocks_3', 'blocks_4')
        for base in comparators:
            other = hit[suite, budget, base]
            delta = found.astype(float) - other
            lo, hi = intervals(delta, possible, scenes, options['bootstrap_repeats'], options['split_seed'])
            differences.append(dict(model=model, budget=budget, method=method, comparator=base, low=lo, high=hi,
                                    delta=(delta.sum(axis=1) / possible.sum(axis=1)).mean(),
                                    rescued=int((found & ~other).sum()), lost=int((~found & other).sum())))
    return rows, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    run = create_run(config, 'mstar-csrd-spaced-blocks')
    print(f'RUN_DIR={run}', flush=True)
    old = resolve_path(config['spaced_blocks']['three_block_run'])
    scenes = np.array([r['scene'] for r in read_json(old / 'identities.json')['test']])
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    rows, paired = [], []
    try:
        with threadpool_limits(limits=threads):
            for model in config['baseline_runs']:
                captured = collect_points(run, config, model, old, scenes)
                m, p = review(model, config, scenes, *captured)
                rows.extend(m)
                paired.extend(p)
                print(f'{model}: checked {len(m)} records', flush=True)
    except Exception as error:
        finish_run(run, 'failed', error=str(error))
        raise
    by_condition, by_model, overall, _ = summarize(rows)
    for name, data in dict(metrics=rows, paired=paired, by_condition=by_condition, by_model=by_model, overall=overall).items():
        write_rows(run / f'{name}.csv', data)
    finish_run(run, 'evaluation_complete', rows=len(rows))


if __name__ == '__main__':
    main()
