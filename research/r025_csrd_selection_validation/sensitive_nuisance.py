"""Test learned nuisance directions with frozen CSRD layer choices and matched-rank controls."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from metric_ablation_report import MODELS
from sensitive_layers import (CONDITIONS, Bank, benign_views, create_run, finish_run, fit_scores, load_config,
                              measure, model_inputs, prior_run, resolve_path, save_json, write_csv)
from sensitive_layers_report import intervals
from mstar_swin_vgg19 import read_json


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_sensitive_nuisance.yaml'
MODES = ('full', 'trained_projection', 'random_projection')
LAYOUTS = ('fixed', 'development_detector')


def estimate_directions(train, features, collect, batch, config):
    rank = config['projection_rank']
    covariances = {i: np.zeros((x.shape[1], x.shape[1])) for i, x in features.items()}
    for scale in config['training_scales']:
        for mode in ('brightness', 'contrast'):
            def transform(x):
                if mode == 'contrast':
                    mean = x.mean((2, 3), keepdim=True)
                    return (mean + scale * (x - mean)).clamp(0, 1)
                return (x * scale).clamp(0, 1)

            _, changed = collect(transform(x) for x in train.split(batch))
            for i, adjusted in changed.items():
                delta = (adjusted - features[i]).astype(np.float64)
                covariances[i] += delta.T @ delta
    rng = np.random.default_rng(config['random_projection_seed'])
    designs = {}
    for i, cov in covariances.items():
        eigenvalues, vectors = np.linalg.eigh(cov)
        if eigenvalues[-rank] <= 0:
            raise ValueError('The benign training pairs did not span the requested rank')
        learned = vectors[:, -rank:]
        random, _ = np.linalg.qr(rng.standard_normal((len(cov), rank)), mode='reduced')
        designs[i] = {'trained_projection': learned, 'random_projection': random}
    return designs


def run_model(model, path, config, source, output):
    archive = read_json(source / f'{model}_choices.json')
    source_lock = read_json(source / f'{model}_lock.json')
    nuisance = {}

    def train_hook(images, features, capture, batch):
        nuisance.update(estimate_directions(images, features, capture, batch, config))

    transforms = {**benign_views(config['benign']), 'new_gamma': lambda x: x.pow(config['held_out_gamma'])}
    _, points, train, ids, query, _, classes, labels, scenes, _ = model_inputs(
        model, path, config, output, all_candidates=True, benign_views=transforms, training_feature_hook=train_hook)
    lock = read_json(output / f'{model}_lock.json')
    for key in ('reference_ids', 'checkpoint_sha256', 'detector_sha256', 'split_sha256'):
        if lock[key] != source_lock[key]:
            raise ValueError(f'The confirmation inputs changed for {model}: {key}')
    names = {p.path: i for i, p in enumerate(points)}
    classes_flat = np.concatenate(classes)
    cuts = np.cumsum([len(x) for x in classes[:-1]])
    eta, gap = (config['detector'][k] for k in ('eta', 'gap_limit'))
    results, per_row = [], {}
    source_positions = {'pgd': (2, 3), 'autoattack': (4, 5)}
    view_positions = {name: i for i, name in enumerate(transforms, 6)}
    clean_correct = classes[1] == labels

    @lru_cache(maxsize=None)
    def scores(layers, projection):
        def apply(x, i):
            if projection == 'full':
                return x
            basis = nuisance[i][projection]
            return x - (x @ basis) @ basis.T

        refs = np.concatenate([apply(train[i][ids], i) for i in layers], axis=-1)
        coordinates = np.concatenate([apply(query[i], i) for i in layers], axis=-1)
        fitted = Bank.fit(refs, eta, gap, prior_run.CertifiedSimplexQP)
        values, _ = fit_scores(fitted, coordinates, classes_flat, config['fixed_dimensions_per_layer'],
                               config['solver_batch_size'], rescore=False)
        return np.split(values['value'], cuts)

    masks = np.empty((len(CONDITIONS), len(labels)), dtype=bool)
    hits = {(l, m): np.empty_like(masks) for l in LAYOUTS for m in MODES}
    coverage = np.zeros(masks.shape, dtype=int)
    for choice in archive['choices']:
        fold, family = choice['fold'], choice['development_family']
        test = np.asarray(choice['test_ids'])
        for view, condition in enumerate(CONDITIONS, 2):
            if view in source_positions[family]:
                continue
            success = clean_correct[test] & (classes[view][test] != labels[test])
            coverage[view - 2, test] += 1
            masks[view - 2, test] = success
            for layout in LAYOUTS:
                layers = tuple(names[name] for name in choice['layouts'][layout])
                for projection in MODES:
                    value = scores(layers, projection)
                    altered = {name: value[i][test] for name, i in view_positions.items()}
                    record, detected = measure(value[1][test], value[view][test], altered, value[0],
                                               clean_correct[test], success)
                    row_key = f'{fold}_{family}_{view}_{layout}_{projection}'
                    hits[layout, projection][view - 2, test] = detected
                    per_row[row_key] = np.vstack([value[1][test], value[view][test], *altered.values(),
                                                  clean_correct[test], success])
                    per_row[f'{row_key}_cal'] = value[0]
                    results.append(dict(model=model, fold=fold, source=family, condition=condition,
                                        layout=layout, projection=projection, **record))
    assert np.all(coverage == 1)
    np.savez_compressed(output / f'{model}_scores.npz', **per_row)
    summary = []
    for (layout, projection), detected in hits.items():
        delta = detected.astype(float) - hits[layout, 'full']
        low, high = intervals(delta, masks, scenes, config['bootstrap_repeats'], config['paired_bootstrap_seed'])
        subset = [r for r in results if (r['layout'], r['projection']) == (layout, projection)]
        fields = ('auroc', 'frozen_fpr', 'frozen_tpr', *(f'fpr_{name}' for name in transforms))
        means = {f: float(np.average([r[f] for r in subset], weights=[r['n_clean'] for r in subset])) for f in fields}
        summary.append(dict(model=model, layout=layout, projection=projection,
                            tpr5=float(np.mean(detected.sum(axis=1) / masks.sum(axis=1))),
                            delta=float(np.mean(delta.sum(axis=1) / masks.sum(axis=1))),
                            low=float(low), high=float(high), **means))
    return results, summary


def audit(output, source, rows, config):
    with (source / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        previous = {(r['model'], int(r['fold']), r['development_family'], r['condition'], r['method']): r
                    for r in csv.DictReader(stream)}
    views = (*benign_views(config['benign']), 'new_gamma')
    for model in config['baseline_runs']:
        with np.load(output / f'{model}_scores.npz', allow_pickle=False) as data:
            for row in (r for r in rows if r['model'] == model):
                view = CONDITIONS.index(row['condition']) + 2
                key = f"{row['fold']}_{row['source']}_{view}_{row['layout']}_{row['projection']}"
                normal, altered, *changes, correct, success = data[key]
                checked, _ = measure(normal, altered, dict(zip(views, changes, strict=True)), data[f'{key}_cal'],
                                     correct.astype(bool), success.astype(bool))
                for metric, value in checked.items():
                    np.testing.assert_allclose(row[metric], value, atol=1e-12)
                if row['projection'] == 'full':
                    earlier = previous[model, row['fold'], row['source'], row['condition'], row['layout']]
                    for metric in ('auroc', 'tpr5', 'frozen_fpr', 'fpr_dark'):
                        np.testing.assert_allclose(row[metric], float(earlier[metric]), atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    source = resolve_path(config['sensitive_run'])
    output = create_run(config, 'mstar-csrd-sensitive-nuisance')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(2)
    rows, summary = [], []
    try:
        with threadpool_limits(limits=2):
            for model, path in config['baseline_runs'].items():
                values, combined = run_model(model, resolve_path(path), config, source, output)
                rows.extend(values)
                summary.extend(combined)
                write_csv(output / 'metrics.csv', rows)
                write_csv(output / 'summary.csv', summary)
        audit(output, source, rows, config)
        save_json(output / 'verification.json', dict(metrics=len(rows), source_controls=120))
        for layout in LAYOUTS:
            print(layout, flush=True)
            for projection in MODES:
                result = [s for s in summary if (s['layout'], s['projection']) == (layout, projection)]
                print(projection, {k: round(float(np.mean([r[k] for r in result])), 4)
                                   for k in ('tpr5', 'auroc', 'fpr_dark', 'fpr_new_gamma')}, flush=True)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', models=list(MODELS))


if __name__ == '__main__':
    main()
