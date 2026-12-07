"""Isolate middle-block location, shallow spatial encoding, and dimension allocation."""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from spaced_blocks import (
    Bank, auc, create_run, finish_run, fit_scores, fit_transform, folds, intervals, load_config, measure, positions,
    prior_run, read_json, resolve_path, save_json, summarize, transform, write_rows,
)
from score import normalized_cka


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_anchor_improvements.yaml'


def spatial_plan(settings):
    plan = {'balanced32': settings['spatial_width'], **settings.get('equal_width_spatial', {})}
    for layout, width in plan.items():
        if not 0 < width < settings['layouts'][layout][0]:
            raise ValueError('Spatial coordinates must use part of the shallow block width')
    return plan


def spatial_methods(layout):
    suffix = '' if layout == 'balanced32' else f'_{layout}'
    return f'shallow_grid{suffix}', f'shuffled_grid{suffix}'


def representation_midpoint(representations):
    changes = np.array([1 - normalized_cka(a, b) for a, b in zip(representations[:-1], representations[1:], strict=True)])
    traveled = np.r_[0., np.cumsum(changes)]
    if traveled[-1] <= 1e-12:
        return (len(representations) - 1) // 2, changes
    return int(np.argmin(np.abs(traveled[1:-1] - traveled[-1] / 2))) + 1, changes


def spatial_grid(values, original_grid, requested_grid, seed=None):
    """Keep centered spatial differences, optionally permuting whole positions within each image."""
    if original_grid % requested_grid:
        raise ValueError('Stored grid cannot be evenly pooled')
    n = len(values)
    ratio = original_grid // requested_grid
    cells = values.reshape(n, -1, requested_grid, ratio, requested_grid, ratio).mean(axis=(3, 5))
    cells = cells.reshape(n, -1, requested_grid ** 2)
    cells -= cells.mean(axis=-1, keepdims=True)
    if seed is not None:
        perm = np.argsort(np.random.default_rng(seed).random((n, 1, requested_grid ** 2)), axis=2)
        cells = np.take_along_axis(cells, perm, axis=2)
    return cells.reshape(n, -1)


def evaluate_model(output, config, model, old, scenes, original_grid):
    settings = config['anchor_improvements']
    prior = resolve_path(config['spaced_blocks']['feature_run'])
    inputs = read_json(prior / f'{model}_inputs.json')
    former = read_json(old / f'{model}_layers.json')
    blocks, conditions = inputs['blocks'], inputs['conditions']
    for key, actual in (('conditions', conditions), ('checkpoint_sha256', inputs['checkpoint_sha256']),
                        ('reference_state_sha256', inputs['reference_state_sha256']), ('cache', inputs['evaluation_cache'])):
        if former[key] != actual:
            raise ValueError(f'Spatial and GAP feature bindings differ at {key}')
    old_roles = ('calibration', 'test', *conditions)
    roles = ('cal17', 'normal', *conditions)
    dim_sets = settings['layouts']
    shallow = blocks[0]
    spatial_by_layout = spatial_plan(settings)
    similarity_width = settings['similarity_width']
    max_width = max(similarity_width, max(max(v) for v in dim_sets.values()), max(config['selection_rules']['budgets']))
    with np.load(prior / f'{model}_features.npz', allow_pickle=False) as pooled, np.load(
        old / f'{model}_features.npz', allow_pickle=False,
    ) as maps, np.load(old / f'{model}_detection_scores.npz', allow_pickle=False) as previous:
        refs, labels = pooled['refs'], pooled['test_y']
        np.testing.assert_array_equal(refs, maps['references'])
        np.testing.assert_array_equal(pooled['train_y'], maps['train_labels'])
        np.testing.assert_array_equal(labels, maps['test_labels'])
        np.testing.assert_array_equal(scenes, pooled['scenes'])
        prediction = [pooled[f'{role}__prediction'] for role in roles]
        for prev_role, values in zip(old_roles, prediction, strict=True):
            np.testing.assert_array_equal(values, maps[f'{prev_role}_pred'])
        eligible = np.stack([(prediction[1] == labels) & (p != labels) for p in prediction[2:]])
        np.testing.assert_array_equal(eligible, previous['eligible'])
        split = np.cumsum([len(p) for p in prediction])[:-1]
        packed_prediction = np.concatenate(prediction)

        # Only normal training features enter either layer-layout rule.
        fitted, projected = {}, {}
        for layer in blocks:
            raw = torch.from_numpy(pooled[f'train__{layer}'])
            fitted[layer] = fit_transform(raw, max_width)
            projected[layer] = transform(raw, fitted[layer]).numpy()
        index = positions(len(blocks), 3)
        midpoint, changes = representation_midpoint([projected[layer][:, :similarity_width] for layer in blocks])
        picks = {'index': [blocks[j] for j in index], 'cka_mid': [blocks[0], blocks[midpoint], blocks[-1]]}
        if picks['index'] != [former['anchors'][key] for key in ('early', 'middle', 'late')]:
            raise ValueError('Index selection changed the existing anchor baseline')
        save_json(output / f'{model}_choices.json', dict(blocks=blocks, picks=picks, adjacent_changes=changes.tolist(),
                                                        random_center_pool=blocks[1:-1], dimensions=dim_sets,
                                                        spatial_dims=spatial_by_layout, spatial_seeds=settings['shuffle_seeds']))

        @lru_cache(maxsize=None)
        def gap(layer):
            query = [transform(torch.from_numpy(pooled[f'{role}__{layer}']), fitted[layer]).numpy() for role in roles]
            return projected[layer][refs], np.concatenate(query)

        @lru_cache(maxsize=None)
        def mixed(width, spatial, seed=None):
            grid = settings['small_grid']
            # Normal and all paired cache outputs for the same image use the same permutation.
            def raw_grid(role):
                offset = {'train': 0, 'calibration': 1}.get(role, 2)
                return torch.from_numpy(spatial_grid(maps[f'{role}__grid__{shallow}'], original_grid, grid,
                                                     None if seed is None else seed + offset))
            original = raw_grid('train')
            fit = fit_transform(original, spatial)
            coordinates = transform(original, fit).numpy()[refs]
            values = [transform(raw_grid(role), fit).numpy() for role in old_roles]
            ref_gap, query_gap = gap(shallow)
            return (np.concatenate([ref_gap[:, :, :width - spatial], coordinates], axis=2),
                    np.concatenate([query_gap[:, :width - spatial], np.concatenate(values)], axis=1))

        @lru_cache(maxsize=None)
        def scores(layers, dims, spatial, seed):
            if list(layers) == picks['index'] and dims == (32, 32, 32) and not spatial:
                return np.concatenate([previous['joint_96_calibration'], *previous['joint_96_scores']])
            blocks_data = [gap(key) for key in layers]
            if spatial:
                blocks_data[0] = mixed(dims[0], spatial, seed)
            if min(b.shape[-1] - d for (b, _), d in zip(blocks_data, dims, strict=True)) < 0:
                raise ValueError('A layer has fewer channels than the requested width')
            factors = np.sqrt(sum(dims) / (len(dims) * np.array(dims)))
            banks, query = zip(*[(b[:, :, :d] * factor, q[:, :d] * factor)
                                 for (b, q), d, factor in zip(blocks_data, dims, factors, strict=True)], strict=True)
            detector = config['detector']
            model_bank = Bank.fit(np.concatenate(banks, axis=2), detector['eta'], detector['gap_limit'],
                                  prior_run.CertifiedSimplexQP)
            calculated, _ = fit_scores(model_bank, np.concatenate(query, axis=1), packed_prediction, dims[0],
                                       config['solver_batch_size'], rescore=False)
            return calculated['value']

        variants = {}
        for suite, layers in picks.items():
            for method, dims in dim_sets.items():
                variants[suite, method] = [(tuple(dims), scores(tuple(layers), tuple(dims), 0, None))]
            for layout, spatial in spatial_by_layout.items():
                dims = tuple(dim_sets[layout])
                ordered, shuffled = spatial_methods(layout)
                variants[suite, ordered] = [(dims, scores(tuple(layers), dims, spatial, None))]
                variants[suite, shuffled] = [(dims, scores(tuple(layers), dims, spatial, seed))
                                             for seed in settings['shuffle_seeds']]
        if settings.get('include_random_midpoint', True):
            dims = tuple(dim_sets['balanced32'])
            variants['control', 'random_midpoint'] = [
                (dims, scores((blocks[0], center, blocks[-1]), dims, 0, None)) for center in blocks[1:-1]
            ]
        stored = dict(labels=labels, scenes=scenes, success=eligible)
        staged = {}
        for key, items in variants.items():
            staged[key] = [dict(zip(roles, np.split(values, split), strict=True)) for _, values in items]
            stored.update({f'{key[0]}_{key[1]}_{i}_{role}': values for i, parts in enumerate(staged[key])
                           for role, values in parts.items()})
        if settings.get('compare_spatial_to_run'):
            prior_run_path = resolve_path(settings['compare_spatial_to_run'])
            older = read_json(prior_run_path / f'{model}_choices.json')
            if (older['picks'] != picks or older['dimensions']['balanced32'] != dim_sets['balanced32']
                    or read_json(prior_run_path / 'metadata.json')['status'] != 'evaluation_complete'):
                raise ValueError('Spatial-ratio comparison uses a different layout or incomplete run')
            with np.load(prior_run_path / f'{model}_scores.npz', allow_pickle=False) as old_scores:
                for identity in ('labels', 'scenes', 'success'):
                    np.testing.assert_array_equal(old_scores[identity], stored[identity])
                dims = tuple(dim_sets['balanced32'])
                for suite in picks:
                    old_grid = {role: old_scores[f'{suite}_shallow_grid_0_{role}'] for role in roles}
                    variants[suite, 'prior_shallow_grid'] = [(dims, np.concatenate(list(old_grid.values())))]
                    staged[suite, 'prior_shallow_grid'] = [old_grid]
                    stored.update({f'{suite}_prior_shallow_grid_0_{role}': values for role, values in old_grid.items()})
        np.savez_compressed(output / f'{model}_scores.npz', **stored)
    rows, paired = compare(config, model, scenes, conditions, labels, eligible, variants, staged)
    print(f'{model}: middle {picks["index"][1]} -> {picks["cka_mid"][1]}, checked {len(rows)} rows', flush=True)
    return rows, paired


def compare(config, model, scenes, conditions, labels, eligible, variants, staged):
    opts = config['selection_rules']
    rows, paired = [], []
    partitions = list(folds(labels, scenes, opts))
    np.testing.assert_array_equal(np.sort(np.concatenate([r[2] for r in partitions])), np.arange(len(labels)))
    hits = {}
    for key, repeats in staged.items():
        suite, method = key
        hits[key] = np.zeros_like(eligible, dtype=float)
        for repeat, data in enumerate(repeats):
            budget = sum(variants[key][repeat][0])
            for fold, (_, cal, test, _) in enumerate(partitions):
                clean = data['normal'][test]
                for i, condition in enumerate(conditions):
                    success = eligible[i, test]
                    changed = data[condition][test]
                    stats, alarms, _ = measure(clean, changed, data['normal'][cal], data['cal17'], success)
                    np.testing.assert_allclose(stats['auroc'], auc(clean, changed[success]), rtol=0, atol=1e-12)
                    hits[key][i, test] += alarms / len(repeats)
                    rows.append(dict(model=model, suite=suite, method=method, budget=str(budget), repeat=repeat,
                                     fold=fold, condition=condition, **stats))
    contrasts = [(('cka_mid', method), ('index', method)) for suite, method in hits if suite == 'index']
    for suite in ('index', 'cka_mid'):
        contrasts.extend(((suite, variant), (suite, base)) for variant, base in (
            ('balanced64', 'balanced32'), ('shallow_wide', 'balanced32'), ('deep_wide', 'balanced32'),
            ('shallow_wide', 'deep_wide'),
        ))
        for layout in spatial_plan(config['anchor_improvements']):
            ordered, shuffled = spatial_methods(layout)
            contrasts.extend(((suite, ordered), (suite, base)) for base in (layout, shuffled))
            if layout != 'balanced32':
                contrasts.append(((suite, ordered), (suite, 'shallow_grid')))
        if ('control', 'random_midpoint') in hits:
            contrasts.append(((suite, 'balanced32'), ('control', 'random_midpoint')))
        if (suite, 'prior_shallow_grid') in hits:
            contrasts.append(((suite, 'shallow_grid'), (suite, 'prior_shallow_grid')))
    for winner, control in contrasts:
        delta = hits[winner] - hits[control]
        lo, hi = intervals(delta, eligible, scenes, opts['bootstrap_repeats'], opts['split_seed'])
        paired.append(dict(model=model, suite=winner[0], method=winner[1], baseline_suite=control[0],
                           baseline=control[1], delta=(delta.sum(axis=1) / eligible.sum(axis=1)).mean(), low=lo, high=hi))
    return rows, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    output = create_run(config, 'mstar-csrd-anchor-improvements')
    print(f'RUN_DIR={output}', flush=True)
    old = resolve_path(config['spaced_blocks']['three_block_run'])
    scenes = np.array([r['scene'] for r in read_json(old / 'identities.json')['test']])
    original_grid = load_config(old / 'config.yaml')['information']['spatial_grid']
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    rows, paired = [], []
    try:
        with threadpool_limits(limits=threads):
            for model in config['baseline_runs']:
                a, b = evaluate_model(output, config, model, old, scenes, original_grid)
                rows.extend(a)
                paired.extend(b)
    except Exception as error:
        finish_run(output, 'failed', error=str(error))
        raise
    by_condition, by_model, overall, _ = summarize(rows)
    for name, data in dict(metrics=rows, paired=paired, by_condition=by_condition, by_model=by_model, overall=overall).items():
        write_rows(output / f'{name}.csv', data)
    finish_run(output, 'evaluation_complete', rows=len(rows))


if __name__ == '__main__':
    main()
