"""Compare all combinations of global and spatial encodings at three frozen blocks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from improve_anchors import (
    Bank, auc, finish_run, fit_scores, fit_transform, folds, intervals, load_config, measure, prior_run,
    read_json, resolve_path, save_json, spatial_grid, summarize, transform, write_rows,
)
from capture_anchor_grids import sha256_file


MASKS = {
    'shallow': (0,), 'middle': (1,), 'deep': (2,),
    'shallow_middle': (0, 1), 'shallow_deep': (0, 2), 'middle_deep': (1, 2),
    'all_three': (0, 1, 2),
}


def score_model(run, config, model, scenes):
    settings = config['all_spatial']
    old_root = resolve_path(config['spaced_blocks']['three_block_run'])
    feature_root = resolve_path(config['spaced_blocks']['feature_run'])
    baseline = resolve_path(settings['baseline_run'])
    inputs = read_json(feature_root / f'{model}_inputs.json')
    grid_source = read_json(run / f'{model}_grid_inputs.json')
    previous_choices = baseline / f'{model}_choices.json'
    if sha256_file(previous_choices) != grid_source['choices_sha256']:
        raise ValueError('Layer selection changed after grid extraction')
    choices = read_json(previous_choices)['picks']
    old_info = read_json(old_root / f'{model}_layers.json')
    if (old_info['conditions'] != inputs['conditions'] or old_info['checkpoint_sha256'] != inputs['checkpoint_sha256']
            or old_info['reference_state_sha256'] != inputs['reference_state_sha256']):
        raise ValueError('Original grid archive uses different model inputs')
    all_layers = list(dict.fromkeys(k for layers in choices.values() for k in layers))
    conditions = inputs['conditions']
    roles = ('cal17', 'normal', *conditions)
    spatial_roles = ('calibration', 'test', *conditions)
    width, spatial = settings['width'], settings['spatial_width']
    if not 0 < spatial < width or width != 64:
        raise ValueError('Both comparisons must use the stored controls at 64 dimensions per block')
    original_grid = load_config(old_root / 'config.yaml')['information']['spatial_grid']
    new_grid = config['anchor_improvements']['small_grid']
    combined, spatial_strength = {}, {}
    with ExitStack() as state:
        pooled = state.enter_context(np.load(feature_root / f'{model}_features.npz', allow_pickle=False))
        grids = state.enter_context(np.load(old_root / f'{model}_features.npz', allow_pickle=False))
        archived = state.enter_context(np.load(baseline / f'{model}_scores.npz', allow_pickle=False))
        supplemental = {}
        if grid_source['taps']:
            supplemental = state.enter_context(np.load(run / f'{model}_extra_grid.npz', allow_pickle=False))
        refs, labels = pooled['refs'], pooled['test_y']
        np.testing.assert_array_equal(refs, grids['references'])
        np.testing.assert_array_equal(labels, archived['labels'])
        np.testing.assert_array_equal(labels, grids['test_labels'])
        np.testing.assert_array_equal(scenes, archived['scenes'])
        np.testing.assert_array_equal(pooled['scenes'], scenes)
        predicates = [pooled[f'{role}__prediction'] for role in roles]
        for source, pred in zip(spatial_roles, predicates, strict=True):
            np.testing.assert_array_equal(grids[f'{source}_pred'], pred)
        eligible = np.stack([(predicates[1] == labels) & (pred != labels) for pred in predicates[2:]])
        np.testing.assert_array_equal(eligible, archived['success'])
        packed = np.concatenate(predicates)
        offsets = np.cumsum([len(p) for p in predicates])[:-1]
        pca_width = max(config['selection_rules']['budgets'])
        train_gap, sample_gap = {}, {}
        for layer in all_layers:
            train = torch.from_numpy(pooled[f'train__{layer}'])
            params = fit_transform(train, pca_width)
            train_gap[layer] = transform(train, params).numpy()[refs]
            joined = [transform(torch.from_numpy(pooled[f'{role}__{layer}']), params).numpy() for role in roles]
            sample_gap[layer] = np.concatenate(joined)
            if train_gap[layer].shape[-1] < width:
                raise ValueError(f'GAP feature is too narrow for {layer}')

        @lru_cache(maxsize=None)
        def augmented(layer, seed):
            origin = supplemental if layer in grid_source['taps'] else grids

            def read_grid(role):
                offset = {'train': 0, 'calibration': 1}.get(role, 2)
                return torch.from_numpy(spatial_grid(origin[f'{role}__grid__{layer}'], original_grid,
                                                     new_grid, None if seed is None else seed + offset))
            first = read_grid('train')
            params = fit_transform(first, spatial)
            if seed is None:
                spatial_strength[layer] = float(params['std'].min())
            train = transform(first, params).numpy()[refs]
            points = [transform(read_grid(role), params).numpy() for role in spatial_roles]
            return (np.concatenate([train_gap[layer][:, :, :width - spatial], train], axis=2),
                    np.concatenate([sample_gap[layer][:, :width - spatial], np.concatenate(points)], axis=1))

        @lru_cache(maxsize=None)
        def calculate(layers, positions, seed=None):
            blocks = [augmented(layer, seed) if i in positions else
                      (train_gap[layer][:, :, :width], sample_gap[layer][:, :width])
                      for i, layer in enumerate(layers)]
            banks, points = zip(*blocks, strict=True)
            detector = config['detector']
            model_bank = Bank.fit(np.concatenate(banks, axis=2), detector['eta'], detector['gap_limit'],
                                  prior_run.CertifiedSimplexQP)
            raw, _ = fit_scores(model_bank, np.concatenate(points, axis=1), packed, width,
                                config['solver_batch_size'], rescore=False)
            return dict(zip(roles, np.split(raw['value'], offsets), strict=True))

        for suite, layers in choices.items():
            for name, original in (('gap_all', 'balanced64'), ('shallow_48_16', 'shallow_grid_balanced64')):
                combined[suite, name] = [{role: archived[f'{suite}_{original}_0_{role}'] for role in roles}]
            for method, mask in MASKS.items():
                combined[suite, method] = [calculate(tuple(layers), mask)]
            combined[suite, 'all_shuffled'] = [calculate(tuple(layers), MASKS['all_three'], seed)
                                               for seed in config['anchor_improvements']['shuffle_seeds']]
        stored = dict(labels=labels, scenes=scenes, success=eligible)
        stored.update({f'{suite}_{method}_{i}_{role}': vals for (suite, method), specs in combined.items()
                       for i, scores in enumerate(specs) for role, vals in scores.items()})
        np.savez_compressed(run / f'{model}_scores.npz', **stored)
    save_json(run / f'{model}_encodings.json', dict(picks=choices, width=width, spatial_width=spatial,
                                                   masks=MASKS, lowest_spatial_std=spatial_strength))
    return labels, eligible, conditions, combined


def measure_model(config, model, scenes, labels, eligible, conditions, combined):
    options = config['selection_rules']
    budget = str(config['all_spatial']['width'] * 3)
    parts = list(folds(labels, scenes, options))
    np.testing.assert_array_equal(np.sort(np.concatenate([part[2] for part in parts])), np.arange(len(labels)))
    rows, paired, hit = [], [], {}
    for (suite, method), variants in combined.items():
        hits = hit[suite, method] = np.zeros_like(eligible, dtype=float)
        for repeat, layout in enumerate(variants):
            for fold, (_, cal, test, _) in enumerate(parts):
                clean = layout['normal'][test]
                for k, condition in enumerate(conditions):
                    positive = eligible[k, test]
                    changed = layout[condition][test]
                    values, alarms, _ = measure(clean, changed, layout['normal'][cal], layout['cal17'], positive)
                    np.testing.assert_allclose(values['auroc'], auc(clean, changed[positive]), rtol=0, atol=1e-12)
                    hits[k, test] += alarms / len(variants)
                    rows.append(dict(model=model, suite=suite, budget=budget, fold=fold, repeat=repeat,
                                     condition=condition, method=method, **values))
    comparisons = [(('cka_mid', 'all_three'), ('index', 'all_three'))]
    for suite in ('index', 'cka_mid'):
        comparisons.extend(((suite, method), (suite, 'gap_all')) for method in MASKS)
        comparisons.extend(((suite, 'all_three'), (suite, other))
                           for other in ('all_shuffled', 'shallow_48_16', 'shallow', 'shallow_middle',
                                         'shallow_deep', 'middle_deep'))
    for proposed, baseline in comparisons:
        delta = hit[proposed] - hit[baseline]
        lo, hi = intervals(delta, eligible, scenes, options['bootstrap_repeats'], options['split_seed'])
        paired.append(dict(model=model, suite=proposed[0], method=proposed[1], comparator_suite=baseline[0],
                           comparator=baseline[1], delta=(delta.sum(1) / eligible.sum(1)).mean(), low=lo, high=hi))
    return rows, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    if read_json(run / 'metadata.json')['status'] not in ('grids_complete', 'evaluation_complete'):
        raise ValueError('The grid capture stage is incomplete')
    path = resolve_path(config['spaced_blocks']['three_block_run'])
    scenes = np.array([r['scene'] for r in read_json(path / 'identities.json')['test']])
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    rows, paired = [], []
    with threadpool_limits(limits=threads):
        for model in config['baseline_runs']:
            captured = score_model(run, config, model, scenes)
            a, b = measure_model(config, model, scenes, *captured)
            rows.extend(a)
            paired.extend(b)
            print(f'{model}: checked {len(a)} rows', flush=True)
    by_condition, by_model, overall, _ = summarize(rows)
    for name, data in dict(metrics=rows, paired=paired, by_condition=by_condition, by_model=by_model,
                           overall=overall).items():
        write_rows(run / f'{name}.csv', data)
    finish_run(run, 'evaluation_complete', rows=len(rows), analysis_sha256=sha256_file(Path(__file__)))


if __name__ == '__main__':
    main()
