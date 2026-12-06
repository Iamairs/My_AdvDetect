"""Controlled CSRD layer, dimension and metric sweeps on five frozen MSTAR classifiers."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from mstar_swin_vgg19 import (
    ROOT, MstarClassifier, calibrate_threshold, choose_device, create_run, finish_run,
    load_config, load_evaluation_cache, read_data, read_json, resolve_path, save_json,
    sha256_file, validate_classifier_dataset, write_csv,
)
from equal_budget import prior_run
from discover import Point
from geometry import alignment
from screening import Bank
from research.r002_shared_reference.detector import fit_transform, transform


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_layers_dimensions_distances.yaml'
CONDITIONS = ('pgd_4_255', 'pgd_8_255', 'autoattack_4_255', 'autoattack_8_255')
MEASURES = ('l2', 'shrink_l2', 'unit_l2', 'cosine_rescore', 'l1_rescore')


def layouts(raw, fixed, primary_count):
    distance = 1 - alignment(raw)
    orders = {}
    for label, sign in (('diverse', 1), ('nearby', -1)):
        chosen = [fixed[1], fixed[2], fixed[0]]
        while len(chosen) < primary_count:
            valid = [i for i in range(len(raw)) if i not in chosen and distance[i, chosen].min() > 1e-8]
            if not valid:
                raise ValueError('Too few distinct feature positions')
            chosen.append(max(valid, key=lambda i: (sign * distance[i, chosen].min(), -i)))
        orders[label] = chosen
    return orders


def metric_coordinates(values, variances, shrinkage, metric):
    if metric == 'unit_l2':
        return [v * (v.shape[1] ** .5 / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)) for v in values]
    if metric == 'shrink_l2':
        adjusted = []
        for v, variance in zip(values, variances, strict=True):
            factor = np.sqrt(variance / ((1 - shrinkage) * variance + shrinkage * variance.mean()))
            adjusted.append(v * (factor / np.sqrt(np.mean(factor ** 2))))
        return adjusted
    return values


def fit_scores(bank, query, classes, dimension, batch_size, *, rescore):
    scores = {'l2': [], 'cosine_rescore': [], 'l1_rescore': []} if rescore else {'value': []}
    start = perf_counter()
    for left in range(0, len(classes), batch_size):
        span = slice(left, left + batch_size)
        labels = torch.from_numpy(classes[span])
        q = torch.from_numpy(query[span]).double()
        gram, linear, constant = bank.coefficients(q, labels)
        value, weights = bank.min_score(gram, linear, constant, labels)
        if not rescore:
            scores['value'].append(value.numpy())
            continue
        scores['l2'].append(value.numpy())
        reconstruction = (weights[:, None] @ bank.references[labels]).squeeze(1)
        original, reconstructed = (v.reshape(len(q), -1, dimension) for v in (q, reconstruction))
        scores['l1_rescore'].append((original - reconstructed).abs().mean((1, 2)).numpy())
        cosine = torch.nn.functional.cosine_similarity(original, reconstructed, dim=2, eps=1e-12)
        scores['cosine_rescore'].append((1 - cosine.clamp(-1, 1)).mean(1).numpy())
    return {key: np.concatenate(values) for key, values in scores.items()}, perf_counter() - start


def model_inputs(model_id, previous, config, output, *, locked_layout=None, all_candidates=False,
                 benign_views=None, training_feature_hook=None):
    baseline = load_config(previous / 'config.yaml')
    baseline['dataset_root'] = config['dataset_root']
    baseline['checkpoints'] = {key: f'checkpoints/classifiers/mstar/{resolve_path(path).name}'
                               for key, path in baseline['checkpoints'].items()}
    manifest = read_json(previous / 'split_manifest.json')
    root, classes, train, y, records = read_data({**baseline, 'split': 'train'})
    _, val_classes, val, val_y, val_rows = read_data({**baseline, 'split': 'val'})
    if (records != manifest['train'] or classes != val_classes or
            sorted(manifest['selection'] + manifest['calibration'], key=lambda row: row['id']) != val_rows):
        raise ValueError('Normal split changed')
    device = choose_device(config['device'])
    weight_path = resolve_path(baseline['checkpoints'][model_id])
    payload = torch.load(weight_path, map_location='cpu', weights_only=True, mmap=True)
    validate_classifier_dataset(payload, root)
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if model.classes != classes:
        raise ValueError('Classifier class order changed')
    fixed_features = baseline['features'][model_id]['stages']
    fixed_names = [fixed_features[i - 1] for i in baseline['csrd']['stages']]
    discovered = prior_run.discover(model, train[:2].to(device), len(classes))
    known = {p.path for p in discovered}
    points = [*discovered, *(Point(name, 'fixed_baseline') for name in fixed_names if name not in known)]
    path_ids = {p.path: i for i, p in enumerate(points)}
    batch = config['feature_batch_size']
    if all_candidates:
        preferred = [points[path_ids[name]] for name in fixed_names]
        points = [*preferred, *(point for point in points if point.path not in fixed_names)]
        _, raw = prior_run.capture(model, points, train.split(batch), device)
        retained, _ = prior_run.unique_representations(points, raw)
        retained = sorted(set(retained) | set(range(len(preferred))))
        points, raw = [points[i] for i in retained], [raw[i] for i in retained]
        used = list(range(len(points)))
        orders = {'fixed': list(range(len(preferred))), 'all': used}
        fits = {i: fit_transform(raw[i], config['fixed_dimensions_per_layer']) for i in used}
        train_banks = {i: transform(raw[i], fits[i]).numpy() for i in used}
        del raw
    elif locked_layout is None:
        print(f'{model_id}: extracting {len(points)} normal feature positions', flush=True)
        _, raw = prior_run.capture(model, points, train.split(batch), device)
        orders = layouts(raw, [path_ids[name] for name in fixed_names], max(config['layer_counts']))
        used = sorted({i for order in orders.values() for i in order})
        width = max(config['total_dimensions']) // min(config['layer_counts'])
        fits = {i: fit_transform(raw[i], width) for i in used}
        train_banks = {i: transform(raw[i], fits[i]).numpy() for i in used}
        del raw
    else:
        orders = {key: [path_ids[name] for name in names] for key, names in locked_layout.items()}
        used = sorted({i for order in orders.values() for i in order})
        print(f'{model_id}: extracting {len(used)} locked feature positions at full width', flush=True)
        _, raw = prior_run.capture(model, [points[i] for i in used], train.split(batch), device)
        train_banks = {i: v.numpy() for i, v in zip(used, raw, strict=True)}
        fits = {}
    points_used = [points[i] for i in used]
    state = previous / model_id / 'detectors.pt'
    ids = torch.load(state, map_location='cpu', weights_only=True, mmap=True)['CSRD']['reference_ids'].numpy()
    if (ids.shape != (len(classes), config['detector']['reference_count']) or
            not np.array_equal(y.numpy()[ids], np.broadcast_to(np.arange(len(classes))[:, None], ids.shape))):
        raise ValueError('Reference identities differ from the expected classes and count')
    save_json(output / f'{model_id}_lock.json', dict(orders={name: [points[i].path for i in paths]
                                                           for name, paths in orders.items()},
              reference_ids=ids.tolist(), checkpoint_sha256=sha256_file(weight_path),
              detector_sha256=sha256_file(state), split_sha256=sha256_file(previous / 'split_manifest.json')))

    def collect(batches):
        logits, data = prior_run.capture(model, points_used, batches, device)
        return logits.argmax(1), {i: (transform(v, fits[i]) if i in fits else v).numpy()
                                  for i, v in zip(used, data, strict=True)}

    if training_feature_hook is not None:
        training_feature_hook(train, train_banks, collect, batch)
    _, _, test, labels, test_rows = read_data({**baseline, 'split': 'test'})
    if test_rows != manifest['test']:
        raise ValueError('Official test split changed')
    cache = {c: (path, clean, changed) for c, path, clean, changed in
             load_evaluation_cache(baseline, root, classes, test, labels, test_rows)[model_id]}
    if set(cache) != set(CONDITIONS):
        raise ValueError('Expected the same four conditions on every backbone')
    calibration = [r['id'] for r in manifest['calibration']]
    cp, cv = next(iter(cache.values()))[1], val[calibration]
    calibration_pred, blocks = collect(cv.split(batch))
    calculated, normal = collect(test.split(batch))
    mismatches = {'clean': int((calculated != cp).sum())}
    views = [blocks, normal]
    all_classes = [calibration_pred, cp]
    for condition in CONDITIONS:
        path, expected_clean, expected = cache[condition]
        np.testing.assert_array_equal(cp, expected_clean)
        print(f'{model_id}: extracting cached {condition}', flush=True)
        images = np.load(path, mmap_mode='r', allow_pickle=False)
        batches = (torch.from_numpy(images[start:start + batch].copy()) for start in range(0, len(images), batch))
        computed, features = collect(batches)
        mismatches[condition] = int((computed != expected).sum())
        views.append(features)
        all_classes.append(expected)
    with np.load(previous / model_id / 'clean_scores.npz', allow_pickle=False) as frozen_calibration:
        all_classes[0] = frozen_calibration['calibration_predictions']
    mismatches['calibration'] = int((calibration_pred != all_classes[0]).sum())
    for condition, change in (benign_views or {}).items():
        print(f'{model_id}: extracting benign {condition}', flush=True)
        predicted, features = collect(change(images) for images in test.split(batch))
        views.append(features)
        all_classes.append(predicted)
    joined = {i: np.concatenate([view[i] for view in views]) for i in used}
    variances = {i: fit['std'].numpy() ** 2 for i, fit in fits.items()}
    data_index = {r['output']: r['parent_scene'] for r in read_json(root / 'conversion_manifest.json')['records']}
    scenes = [data_index[r['path']] for r in test_rows]
    return orders, points, train_banks, ids, joined, variances, all_classes, labels.numpy(), scenes, mismatches


def sweep(model_id, previous, config, output):
    orders, points, train, ids, query, variances, classes, labels, scenes, mismatch = model_inputs(
        model_id, previous, config, output)
    cuts = np.cumsum([len(p) for p in classes[:-1]])
    targets = np.concatenate(classes)
    results = dict(labels=labels, scenes=np.asarray(scenes), predictions=np.stack(classes[1:]),
                   calibration_predictions=classes[0])
    manifest, unavailable = [], []
    per_layer = config['fixed_dimensions_per_layer']
    for layout, order in orders.items():
        counts = config['layer_counts'] if layout == 'diverse' else config['layer_layout_sensitivity']
        for count in counts:
            chosen = order[:count]
            budgets = (sorted(set([*config['total_dimensions'], count * per_layer])) if layout == 'diverse'
                       else sorted({config['total_dimensions'][0], count * per_layer}))
            for width in budgets:
                dimension, rest = divmod(width, count)
                name = f'{layout}_{count}_{width}'
                if rest:
                    raise ValueError(f'Width {width} cannot be divided equally across {count} layers')
                width_limits = {points[i].path: train[i].shape[1] for i in chosen if train[i].shape[1] < dimension}
                if width_limits:
                    unavailable.append(dict(layout=layout, layers=count, width=width, dimension=dimension,
                                            limits=width_limits))
                    print(f'{model_id}: skip {name}, available dimensions {width_limits}', flush=True)
                    continue
                print(f'{model_id}: {name}', flush=True)
                references = [train[i][ids, :dimension] for i in chosen]
                all_points = [query[i][:, :dimension] for i in chosen]
                variance = [variances[i][:dimension] for i in chosen]
                for metric in (('l2', 'shrink_l2', 'unit_l2') if layout == 'diverse' else ('l2',)):
                    ref_shape = references[0].shape
                    ref = metric_coordinates([r.reshape(-1, dimension) for r in references], variance,
                                             config['variance_shrinkage'], metric)
                    query_view = metric_coordinates(all_points, variance, config['variance_shrinkage'], metric)
                    bank = Bank.fit(np.concatenate([r.reshape(ref_shape) for r in ref], axis=2),
                                    config['detector']['eta'], config['detector']['gap_limit'],
                                    prior_run.CertifiedSimplexQP)
                    rescoring = metric == 'l2' and layout == 'diverse'
                    scores, seconds = fit_scores(bank, np.concatenate(query_view, axis=1), targets, dimension,
                                                 config['solver_batch_size'], rescore=rescoring)
                    for method, values in scores.items():
                        key = f'{name}_{metric if method == "value" else method}'
                        results[key] = values
                        manifest.append(dict(key=key, layout=layout, layers=count, width=width, dimension=dimension,
                                             metric=metric if method == 'value' else method, seconds=seconds,
                                             paths=[points[i].path for i in chosen]))
    results['split_offsets'] = cuts
    np.savez_compressed(output / f'{model_id}_scores.npz', **results)
    save_json(output / f'{model_id}_variants.json', dict(variants=manifest, unavailable=unavailable,
                                                         replay_mismatches=mismatch))
    print(f'{model_id}: saved {len(manifest)} variants; replay differences {mismatch}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--model', action='append')
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = load_config(args.config)
    models = config['baseline_runs'] if args.model is None else args.model
    if args.resume:
        output = resolve_path(args.resume)
        meta_file = output / 'metadata.json'
        metadata = read_json(meta_file)
        if (metadata['command'] != 'mstar-csrd-factorial' or metadata['status'] != 'failed'
                or load_config(output / 'config.yaml') != config):
            raise ValueError('Expected a failed run with the same experiment configuration')
        metadata['previous_failure'] = metadata.pop('error', None)
        metadata['status'] = 'running'
        save_json(meta_file, metadata)
    else:
        output = create_run(config, 'mstar-csrd-factorial')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(2)
    try:
        with threadpool_limits(limits=2):
            for model in models:
                if args.resume and all((output / f'{model}_{suffix}').is_file() for suffix in ('variants.json', 'scores.npz')):
                    print(f'{model}: retaining completed results', flush=True)
                    continue
                sweep(model, resolve_path(config['baseline_runs'][model]), config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', models=list(models))


if __name__ == '__main__':
    main()
