"""Test cross-layer relations and shared-reference explanations on frozen caches."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
import torch
from threadpoolctl import threadpool_limits

from evaluate_six_attacks import (
    Bank, auc, create_run, finish_run, fit_transform, folds, frozen_detector, load_config,
    measure, prior_run, read_json, resolve_path, save_json, sha256_file, summarize, write_rows,
)
from research.r002_shared_reference.detector import transform

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_mechanism_audit.yaml'


def qp(references, points, classes, config):
    bank = Bank.fit(references, config['detector']['eta'], config['detector']['gap_limit'], prior_run.CertifiedSimplexQP)
    values, weights = [], []
    for offset in range(0, len(points), config['solver_batch_size']):
        span = slice(offset, offset + config['solver_batch_size'])
        labels = torch.as_tensor(classes[span])
        value, weight = bank.min_score(*bank.coefficients(points[span], labels), labels)
        values.append(value.numpy())
        weights.append(weight.numpy())
    return np.concatenate(values), np.concatenate(weights)


def fit_relation(z, y, indices, ridge, shuffle=None, global_fit=False):
    source, target = z[:, :32] / np.sqrt(96), z[:, 32:] / np.sqrt(96)
    models = []
    rng = np.random.default_rng(shuffle)
    for label in range(10):
        ids = indices if global_fit else indices[y[indices] == label]
        x, out = source[ids], target[ids].copy()
        if shuffle is not None:
            for category in np.unique(y[ids]):
                local = np.flatnonzero(y[ids] == category)
                out[local] = out[rng.permutation(local)]
        mx, my = x.mean(0), out.mean(0)
        x, out = x - mx, out - my
        b = np.linalg.solve(x.T @ x / len(x) + ridge * np.eye(x.shape[1]), x.T @ out / len(x))
        models.append((b, mx, my))
    return models


def residual(z, labels, models):
    source, target = z[:, :32] / np.sqrt(96), z[:, 32:] / np.sqrt(96)
    values = np.empty(len(z))
    for label, (b, mx, my) in enumerate(models):
        selected = labels == label
        values[selected] = ((target[selected] - my - (source[selected] - mx) @ b) ** 2).sum(1)
    return values


def model_audit(name, config, output):
    start = perf_counter()
    options = config['mechanism']
    prior = resolve_path(config['spaced_blocks']['feature_run'])
    spatial = resolve_path(config['spaced_blocks']['three_block_run'])
    frozen = resolve_path(options['frozen_run'])
    inputs = read_json(prior / f'{name}_inputs.json')
    layers = read_json(frozen / f'{name}_choices.json')['picks']['cka_mid']
    grid_info = load_config(spatial / 'config.yaml')['information']
    old_roles, roles = ['train', 'calibration', 'test', *inputs['conditions']], ['train', 'cal17', 'normal', *inputs['conditions']]
    with np.load(prior / f'{name}_features.npz', allow_pickle=False) as pooled, np.load(
            spatial / f'{name}_features.npz', allow_pickle=False) as grids:
        encode, _, _ = frozen_detector(config, grid_info, layers, pooled, grids)
        z = {role: encode([pooled[f'{role}__{layer}'] for layer in layers], grids[f'{old}__grid__{layers[0]}'])
             for old, role in zip(old_roles, roles, strict=True)}
        train_y, labels, scenes, refs = pooled['train_y'], pooled['test_y'], pooled['scenes'], pooled['refs']
        pred = {role: pooled[f'{role}__prediction'] for role in roles[1:]}
        late_fit = fit_transform(torch.from_numpy(pooled[f'train__{layers[-1]}']), 96)
        late_train = transform(torch.from_numpy(pooled[f'train__{layers[-1]}']), late_fit).numpy()
        late_points = np.concatenate([transform(torch.from_numpy(pooled[f'{role}__{layers[-1]}']), late_fit).numpy()
                                      for role in roles[1:]])
    identities = read_json(spatial / 'identities.json')
    train_scenes = np.array([r['scene'] for r in identities['train']])
    np.testing.assert_array_equal(train_y, [r['label'] for r in identities['train']])
    fraction = options['training_development_fraction']
    fold_count = round(1 / fraction)
    if not np.isclose(1 / fold_count, fraction):
        raise ValueError('Development fraction must be the reciprocal of an integer')
    fit, dev = next(StratifiedGroupKFold(fold_count, shuffle=True, random_state=options['seed']).split(train_y, train_y, train_scenes))
    assert not set(train_scenes[fit]) & set(train_scenes[dev])
    models = {}
    losses = []
    for ridge in options['ridge']:
        candidate = fit_relation(z['train'], train_y, fit, ridge)
        losses.append(float(residual(z['train'][dev], train_y[dev], candidate).mean()))
        models[ridge] = candidate
    chosen = options['ridge'][int(np.argmin(losses))]
    relation = models[chosen]
    save_json(output / f'{name}_relation.json', dict(ridge=chosen,
              classes=[dict(matrix=b.tolist(), source_mean=mx.tolist(), target_mean=my.tolist()) for b, mx, my in relation]))
    global_relation = fit_relation(z['train'], train_y, fit, chosen, global_fit=True)
    shuffled = [fit_relation(z['train'], train_y, fit, chosen, shuffle=seed) for seed in options['shuffle_seeds']]
    split = read_json(resolve_path(config['baseline_runs'][name]) / 'split_manifest.json')
    cal_y = np.array([r['label'] for r in split['calibration']])
    relation_rows = []
    for role, truth in [('cal17', cal_y), ('normal', labels)]:
        real = residual(z[role], truth, relation)
        null = np.mean([residual(z[role], truth, m) for m in shuffled], axis=0)
        mean = np.array([relation[c][2] for c in truth])
        baseline = ((z[role][:, 32:] / np.sqrt(96) - mean) ** 2).sum(1)
        relation_rows.append(dict(model=name, role=role, real_mse=float(real.mean()), shuffle_mse=float(null.mean()),
                                  mean_mse=float(baseline.mean()), r2_vs_class_mean=float(1 - real.mean() / baseline.mean()),
                                  real_shuffle_ratio=float(real.mean() / null.mean())))
    packed = np.concatenate([z[r] for r in roles[1:]])
    predictions = np.concatenate([pred[r] for r in roles[1:]])
    offsets = np.cumsum([len(z[r]) for r in roles[1:]])[:-1]
    references = z['train'][refs]
    joint, _ = qp(references, packed, predictions, config)
    with np.load(frozen / f'{name}_scores.npz', allow_pickle=False) as old:
        expected = np.concatenate([old[f'cka_mid_shallow_grid_0_{r}'] for r in roles[1:]])
        np.testing.assert_allclose(joint, expected, rtol=0, atol=1e-9)
    independent, weight = [], []
    variants = dict(shared=joint)
    variants['last96'] = qp(late_train[refs], late_points, predictions, config)[0]
    for layer in range(3):
        part = slice(layer * 32, (layer + 1) * 32)
        value, w = qp(references[:, :, part], packed[:, part], predictions, config)
        independent.append(value)
        weight.append(w)
        variants[f'single_{layer}'] = value
    variants['independent'] = np.mean(independent, axis=0)
    difference = joint - variants['independent']
    if difference.min() < -2 * config['detector']['gap_limit']:
        raise ValueError('Shared cost lower than independent beyond solver tolerance')
    variants['constraint_gap'] = np.maximum(difference, 0)
    weights = np.stack(weight)
    dispersion = ((weights - weights.mean(0, keepdims=True)) ** 2).sum(2).mean(0)
    if np.min(difference - config['detector']['eta'] * dispersion) < -3 * config['detector']['gap_limit']:
        raise ValueError('Strong-convexity lower bound failed')
    shuffled_cost = []
    for seed in options['shuffle_seeds']:
        rng = np.random.default_rng(seed)
        shuffled_ref = references.copy()
        for category in range(10):
            for layer in (1, 2):
                part = slice(32 * layer, 32 * (layer + 1))
                shuffled_ref[category, :, part] = references[category, rng.permutation(64), part]
        shuffled_cost.append(qp(shuffled_ref, packed, predictions, config)[0])
    variants['shuffled_identity'] = np.mean(shuffled_cost, axis=0)
    variants['linear_relation'] = residual(packed, predictions, relation)
    variants['global_relation'] = residual(packed, predictions, global_relation)
    variants['shuffled_relation'] = np.mean([residual(packed, predictions, m) for m in shuffled], axis=0)
    lower = np.zeros(len(packed))
    for label, (b, mx, my) in enumerate(relation):
        r = references[label]
        ref_error = r[:, 32:] / np.sqrt(96) - my - (r[:, :32] / np.sqrt(96) - mx) @ b
        epsilon = np.sqrt((ref_error ** 2).sum(1)).max()
        selected = predictions == label
        mismatch = np.sqrt(variants['linear_relation'][selected])
        lower[selected] = np.maximum(mismatch - epsilon, 0) ** 2 / (1 + np.linalg.norm(b, 2) ** 2)
    eta = config['detector']['eta']
    assert np.min(joint - lower - eta / 64) >= -2 * config['detector']['gap_limit']
    staged = {key: dict(zip(roles[1:], np.split(value, offsets), strict=True)) for key, value in variants.items()}
    diagnostics = dict(zip(roles[1:], np.split(np.stack([dispersion, lower]), offsets, axis=1), strict=True))
    stored = dict(labels=labels, scenes=scenes, train_fit_ids=fit, train_dev_ids=dev, reference_ids=refs,
                  **{f'{r}_pred': v for r, v in pred.items()})
    stored['true_relation_normal'] = residual(z['normal'], labels, relation)
    rows, paired, mechanism_rows = [], [], []
    for condition in inputs['conditions']:
        success = (pred['normal'] == labels) & (pred[condition] != labels)
        stored[f'{condition}_success'] = success
        stored[f'true_relation_{condition}'] = residual(z[condition], labels, relation)
        for method, data in staged.items():
            for fold, (_, cal, test, _) in enumerate(folds(labels, scenes, config['selection_rules'])):
                stats, alarms, fixed = measure(data['normal'][test], data[condition][test], data['normal'][cal], data['cal17'], success[test])
                rows.append(dict(model=name, budget='96', suite='mechanism', method=method, fold=fold, repeat=0,
                                 condition=condition, **stats))
                stored[f'{method}_{condition}_fold{fold}_hit'] = alarms
                if method == 'shared':
                    stored[f'{condition}_fold{fold}_shared'] = alarms
        for method in ('independent', 'single_0', 'single_1', 'single_2', 'last96', 'linear_relation', 'shuffled_identity'):
            gained = lost = 0
            for fold, (_, _, test, _) in enumerate(folds(labels, scenes, config['selection_rules'])):
                shared = stored[f'{condition}_fold{fold}_shared']
                baseline = stored[f'{method}_{condition}_fold{fold}_hit']
                gained += int((shared & ~baseline).sum())
                lost += int((~shared & baseline).sum())
            paired.append(dict(model=name, condition=condition, baseline=method, success=int(success.sum()),
                               gained=gained, lost=lost, net=(gained - lost) / success.sum()))
        for group, mask, role in [('normal_correct', pred['normal'] == labels, 'normal'),
                                  ('normal_wrong', pred['normal'] != labels, 'normal'), ('successful_attack', success, condition)]:
            if mask.any():
                mechanism_rows.append(dict(model=name, condition=condition, group=group, count=int(mask.sum()),
                    relation_mean=float(staged['linear_relation'][role][mask].mean()),
                    shared_mean=float(staged['shared'][role][mask].mean()),
                    gap_mean=float(staged['constraint_gap'][role][mask].mean()),
                    weight_variance=float(diagnostics[role][0, mask].mean()),
                    nonzero_bound=float((diagnostics[role][1, mask] > 0).mean())))
    for key, data in staged.items():
        stored.update({f'{key}_{r}': value for r, value in data.items()})
    stored.update({f'weight_variance_{r}': values[0] for r, values in diagnostics.items()})
    stored.update({f'lower_bound_{r}': values[1] for r, values in diagnostics.items()})
    np.savez_compressed(output / f'{name}_scores.npz', **stored)
    save_json(output / f'{name}_audit.json', dict(inputs=inputs, layers=layers, ridge=chosen, development_mse=losses,
              fit_scenes=len(np.unique(train_scenes[fit])), dev_scenes=len(np.unique(train_scenes[dev])),
              minimum_constraint_gap=float(difference.min()), seconds=perf_counter() - start,
              gap_weight_spearman=float(spearmanr(difference, dispersion).statistic)))
    print(f'{name}: complete in {perf_counter()-start:.1f}s; ridge {chosen}', flush=True)
    return rows, paired, relation_rows, mechanism_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    config = load_config(parser.parse_args().config)
    output = create_run(config, 'mstar-csrd-mechanism-audit')
    print(f'RUN_DIR={output}', flush=True)
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    aggregate = [[], [], [], []]
    try:
        with threadpool_limits(limits=threads):
            for name in config['mechanism']['models']:
                for collection, values in zip(aggregate, model_audit(name, config, output), strict=True):
                    collection.extend(values)
                by_condition, by_model, overall, _ = summarize(aggregate[0])
                for filename, data in [('metrics', aggregate[0]), ('paired', aggregate[1]),
                    ('normal_relations', aggregate[2]), ('groups', aggregate[3]),
                    ('by_condition', by_condition), ('by_model', by_model), ('overall', overall)]:
                    write_rows(output / f'{filename}.csv', data)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', rows=len(aggregate[0]))


if __name__ == '__main__':
    main()
