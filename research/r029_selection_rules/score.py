"""Freeze candidate pools on normal training data and score all allowed layouts."""
from __future__ import annotations

import argparse
from itertools import combinations
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from extract import load_config, read_json, resolve_path, save_json, finish_run
from compare import Bank, fit_scores, fit_transform, prior_run, transform


def normalized_cka(x, y):
    a, b = [v.astype(np.float64) - v.mean(0, dtype=np.float64) for v in (x, y)]
    denominator = np.linalg.norm(a.T @ a, 'fro') * np.linalg.norm(b.T @ b, 'fro')
    return float(np.clip(np.linalg.norm(a.T @ b, 'fro') ** 2 / denominator, 0, 1)) if denominator else 0.


def split_blocks(names, adjacent, options):
    """Use robust training-set jumps and permit a variable number of stages."""
    min_span = options['boundary_min_segment']
    threshold = np.median(adjacent) + options['boundary_sigma'] * 1.4826 * np.median(
        np.abs(adjacent - np.median(adjacent)),
    )
    changepoints = [0, len(names)]
    for pos in np.argsort(-adjacent, kind='stable') + 1:
        if len(changepoints) == options['candidate_count'] + 1:
            break
        if adjacent[pos - 1] <= threshold or any(abs(pos - old) < min_span for old in changepoints):
            continue
        changepoints.append(int(pos))
    changepoints.sort()
    segments = [names[a:b] for a, b in zip(changepoints[:-1], changepoints[1:], strict=True)]
    return segments, threshold


def pool(names, features, options):
    blocks = [features[layer] for layer in names]
    adjacent = np.array([1 - normalized_cka(a, b) for a, b in zip(blocks[:-1], blocks[1:], strict=True)])
    segments, boundary_cut = split_blocks(names, adjacent, options)

    def representative(segment):
        if len(segment) == 1:
            return segment[0]
        ratings = [np.mean([normalized_cka(features[base], features[other]) for other in segment if other != base])
                   for base in segment]
        return segment[int(np.argmax(ratings))]

    boundary = [representative(seg) for seg in segments]
    def spaced(count):
        if count == 1:
            return [names[(len(names) - 1) // 2]]
        poses = np.linspace(0, len(names) - 1, count).round().astype(int)
        return [names[idx] for idx in poses]

    uniform, matched = spaced(options['candidate_count']), spaced(len(boundary))
    return dict(uniform=uniform, boundary=boundary, uniform_matched=matched, segments=segments,
                dissimilarities=adjacent.tolist(), boundary_cut=float(boundary_cut))


def candidates(pools, fixed, block_order, dimensions, budget, options):
    def layout(items):
        return tuple(sorted(items))

    def possible(combo):
        per_layer, extra = divmod(budget, len(combo))
        return extra == 0 and min(dimensions[layer] for layer in combo) >= per_layer

    def enumerate_pool(names):
        return [layout(parts) for k in range(1, min(options['maximum_layers'], len(names)) + 1)
                for parts in combinations(names, k) if possible(parts)]

    def anchor(names):
        for count in range(min(options['maximum_layers'], len(names)), 0, -1):
            positions = np.linspace(0, len(names) - 1, count).round().astype(int) if count > 1 else [len(names) - 1]
            combo = layout([names[p] for p in positions])
            if possible(combo):
                return combo
        return layout(fixed)

    control = dict(fixed=layout(fixed), late_only=layout(block_order[-1:]),
                   uniform_fixed=anchor(pools['uniform']), boundary_fixed=anchor(pools['boundary']))
    for name, items in control.items():
        if not possible(items):
            raise ValueError(f'Unavailable control {name} at budget {budget}')
    members = {key: enumerate_pool(pools[key]) for key in ('uniform', 'boundary', 'uniform_matched')}
    layouts = list(dict.fromkeys([*control.values(), *(item for pool in members.values() for item in pool)]))
    return layouts, {key: [layouts.index(item) for item in values] for key, values in members.items()}, {
        name: layouts.index(item) for name, item in control.items()
    }


def run_model(run, model, config):
    inputs = read_json(run / f'{model}_inputs.json')
    options, detector = config['selection_rules'], config['detector']
    roles = ('cal17', 'normal', *inputs['conditions'])
    with np.load(run / f'{model}_features.npz', allow_pickle=False) as features:
        refs = features['refs']
        prediction = {role: features[f'{role}__prediction'] for role in roles}
        rank = np.argsort(-features['normal__logits'], axis=1, kind='stable')
        rival = rank[np.arange(len(rank)), np.argmax(rank != prediction['normal'][:, None], axis=1)]
        if np.any(rival == prediction['normal']):
            raise ValueError('The clean proxy must consider a different predicted class')
        flat_classes = np.concatenate([*prediction.values(), rival])
        offsets = np.cumsum([len(prediction[role]) for role in roles])
        taps = list(dict.fromkeys(inputs['blocks'] + inputs['fixed']))
        max_width = max(options['budgets'])
        train, query = {}, {}
        for name in taps:
            raw = torch.from_numpy(features[f'train__{name}'])
            fitted = fit_transform(raw, max_width)
            train[name] = transform(raw, fitted).numpy()
            test = [transform(torch.from_numpy(features[f'{role}__{name}']), fitted).numpy() for role in roles]
            query[name] = np.concatenate([*test, test[1]], axis=0)
        book = pool(inputs['blocks'], {layer: value[:, :options['cka_width']] for layer, value in train.items()}, options)
        prep = {}
        for budget in options['budgets']:
            layouts, members, control = candidates(book, inputs['fixed'], inputs['blocks'], inputs['widths'], budget, options)
            prep[str(budget)] = dict(layouts=[list(combo) for combo in layouts], members=members, control=control)
        save_json(run / f'{model}_candidate_lock.json', dict(**book, budgets=prep, blocks=inputs['blocks']))

        archive = dict(scenes=features['scenes'], labels=features['test_y'], rival_class=rival,
                       **{f'{r}_pred': values for r, values in prediction.items()})
        computed = {}
        for budget, recipe in prep.items():
            start = perf_counter()
            print(f'{model} / {budget}: scoring {len(recipe["layouts"])} fixed layouts', flush=True)
            all_scores = []
            for layers in recipe['layouts']:
                width = int(budget) // len(layers)
                bank = np.concatenate([train[layer][refs, :width] for layer in layers], axis=2)
                points = np.concatenate([query[layer][:, :width] for layer in layers], axis=1)
                fit = Bank.fit(bank, detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)
                scores, _ = fit_scores(fit, points, flat_classes, width, config['solver_batch_size'], rescore=False)
                all_scores.append(scores['value'])
            for role, values in zip((*roles, 'rival'), np.split(np.stack(all_scores), offsets, axis=1), strict=True):
                archive[f'{budget}_{role}'] = values
            computed[budget] = dict(layout_count=len(all_scores), seconds=perf_counter() - start)
        np.savez_compressed(run / f'{model}_scores.npz', **archive)
        save_json(run / f'{model}_scoring.json', computed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    if read_json(run / 'metadata.json')['status'] not in ('features_complete', 'scores_complete', 'evaluation_complete'):
        raise ValueError('Expected a completed extraction')
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            for model in config['run_models']:
                run_model(run, model, config)
    except BaseException as error:
        finish_run(run, 'failed', stage='score', error=str(error))
        raise
    finish_run(run, 'scores_complete')


if __name__ == '__main__':
    main()
