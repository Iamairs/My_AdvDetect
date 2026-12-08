"""Evaluate detectors on A-ConvNet-GAP128 with immutable MSTAR image caches."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluate_six_attacks import (
    Bank, ScoreCapture, auc, choose_device, create_run, finish_run, fit_scores, fit_transform,
    folds, load_config, measure, prior_run, read_cache, read_json, resolve_path, save_json, sha256_file,
    spatial_grid, summarize, transform, write_rows,
)
from improve_anchors import representation_midpoint
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.detectors.baselines.sar import FeatureSqueezingDetector, MahalanobisDetector
from advdetect.models.mstar import MstarClassifier
from research.r002_shared_reference.detector import choose_medoids
from research.r015_sar_benchmark.comparison import FeatureView, collect, fit_lr, lr_scores, md_vectors
from research.r028_layer_information.extract import read_data


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_aconvnet_gap128_replay.yaml'


def fit_csrd(model, train, labels, settings, config, info, device):
    blocks, batch = settings['backbone_blocks'], settings['batch_size']
    capture = ScoreCapture(model, blocks, blocks[:1], info, device)
    training, _ = capture.collect(train, batch, False)
    projected = {name: fit_transform(torch.from_numpy(training[f'gap__{name}']), max(settings['widths']))
                 for name in blocks}
    global_train = {name: transform(torch.from_numpy(training[f'gap__{name}']), projected[name]) for name in blocks}
    mid, _ = representation_midpoint([global_train[name][:, :32].numpy() for name in blocks])
    layers = [blocks[0], blocks[mid], blocks[-1]]
    widths = settings['widths']
    spatial_dim = settings['spatial_width']
    gap_widths = [widths[0] - spatial_dim, *widths[1:]]
    key = f'grid__{layers[0]}'

    def grid(data):
        return torch.from_numpy(spatial_grid(data[key], info['spatial_grid'], config['anchor_improvements']['small_grid']))

    spatial = fit_transform(grid(training), spatial_dim)
    scale = np.sqrt(sum(widths) / (len(widths) * np.asarray(widths)))

    def embed(data):
        parts = [transform(torch.from_numpy(data[f'gap__{name}']), projected[name])[:, :w]
                 for name, w in zip(layers, gap_widths, strict=True)]
        if [part.shape[1] for part in parts] != gap_widths:
            raise ValueError('Resolved CSRD layer has insufficient feature width')
        parts[0] = torch.cat([parts[0], transform(grid(data), spatial)], dim=1)
        return torch.cat([p * s for p, s in zip(parts, scale, strict=True)], dim=1)

    train_embed = embed(training)
    detector = config['detector']
    refs = []
    for label in range(len(model.classes)):
        candidates = torch.where(labels == label)[0]
        refs.append(candidates[choose_medoids(train_embed[candidates], detector['reference_count'], detector['seed'] + label)])
    refs = torch.stack(refs)
    bank = Bank.fit(train_embed[refs], detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)

    def score(images, expected_prediction):
        features, predictions = capture.collect(images, batch, False, layers)
        np.testing.assert_array_equal(predictions, expected_prediction)
        values, _ = fit_scores(bank, embed(features).numpy(), predictions, widths[0], config['solver_batch_size'],
                               rescore=False)
        return values['value']

    return score, layers, refs


def fit_baselines(model, train, selection, labels, selection_labels, settings, config, device):
    view = FeatureView(model, dict(stages=settings['backbone_blocks'], lr_layers=settings['lr_layers'], head=settings['head']))
    batch = settings['batch_size']
    training = collect(view, train.to(device), batch)
    development = collect(view, selection.to(device), batch)
    lr, history = fit_lr(training, development, labels, selection_labels, config['lr'], config['seed'], device)
    md = MahalanobisDetector(view, **config['md'])
    md.fit_features(training[1], labels, len(model.classes))
    md.scales = md_vectors(training[1], md, device).mean(0).clamp_min(1e-6)
    fs = FeatureSqueezingDetector(view, **config['fs'])

    @torch.no_grad()
    def score(images):
        arrays = {key: [] for key in ('prediction', 'FS', 'MD', 'LR')}
        for offset in range(0, len(images), batch):
            x = images[offset:offset + batch]
            x = (x if torch.is_tensor(x) else torch.from_numpy(x.copy())).to(device)
            logits, maps, features, targets = collect(view, x, batch)
            arrays['prediction'].append(logits.argmax(1).cpu().numpy())
            arrays['FS'].append(fs(x)[1].cpu().numpy())
            arrays['MD'].append((md_vectors(maps, md, device) / md.scales).mean(1).numpy())
            arrays['LR'].append(lr_scores(lr, features, targets, batch).numpy())
        return {key: np.concatenate(values) for key, values in arrays.items()}

    return score, history


def run(config, output):
    start = perf_counter()
    settings = config['aconvnet_replay']
    device = choose_device(config['device'])
    source = settings['cache_source']
    source_run = resolve_path(config['baseline_runs'][source])
    options = load_config(source_run / 'config.yaml')
    split = read_json(source_run / 'split_manifest.json')
    root, classes, test, labels, test_rows = read_data({**config, 'split': 'test'})
    _, _, train, train_labels, train_rows = read_data({**config, 'split': 'train'})
    _, _, val, val_labels, val_rows = read_data({**config, 'split': 'val'})
    if (test_rows != split['test'] or train_rows != split['train'] or
            sorted(split['selection'] + split['calibration'], key=lambda row: row['id']) != val_rows):
        raise ValueError('Normal data disagree with archived split')
    checkpoint = resolve_path(settings['checkpoint'])
    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    validate_classifier_dataset(payload, root)
    if payload['architecture'] != 'aconvnet_gap128_gray_mstar' or payload['image_size'] != 128:
        raise ValueError('Expected an A-ConvNet checkpoint that processes full 128px chips')
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if model.classes != classes:
        raise ValueError('Classifier class order differs')

    # All fitting is performed before loading any evaluation cache.
    print('Fitting CSRD, LR and MD with normal training data', flush=True)
    info = load_config(resolve_path(config['spaced_blocks']['three_block_run']) / 'config.yaml')['information']
    csrd, layers, refs = fit_csrd(model, train, train_labels, settings, config, info, device)
    selection = [row['id'] for row in split['selection']]
    calibration = [row['id'] for row in split['calibration']]
    baselines, lr_history = fit_baselines(model, train, val[selection], train_labels, val_labels[selection],
                                          settings, options, device)

    def score(images):
        values = baselines(images)
        values['CSRD'] = csrd(images, values['prediction'])
        return values

    normal, calibrate = score(test), score(val[calibration])
    labels = labels.numpy()
    clean_correct = normal['prediction'] == labels
    digest = sha256_file(root / 'conversion_manifest.json')
    source_weights = resolve_path(config['checkpoint_dir']) / options['checkpoints'][source].split('/')[-1]
    source_sha = sha256_file(source_weights)
    standard = resolve_path(options['evaluation_cache'])
    extra = resolve_path(config['six_attacks']['extra_cache'])
    conditions = [(standard, f'{method}_{budget}_255') for method in ('pgd', 'autoattack') for budget in (4, 8)]
    conditions += [(extra, condition) for condition in config['six_attacks']['extra_conditions']]
    for cache in (standard, extra):
        identity = read_json(cache / 'inputs.json')
        if (identity['samples'] != test_rows or identity['class_names'] != classes or identity['split'] != 'test' or
                identity['conversion_manifest_sha256'] != digest or read_json(cache / 'metadata.json')['status'] != 'complete'):
            raise ValueError(f'Cache data identity differs: {cache}')
    methods = ('CSRD', 'FS', 'MD', 'LR')
    stored = dict(labels=labels, clean_pred=normal['prediction'], refs=refs.numpy(),
                  **{f'{m}_clean': normal[m] for m in methods}, **{f'{m}_calibration': calibrate[m] for m in methods})
    results, audit = [], {}
    for cache, condition in conditions:
        folder = cache / source / condition
        manifest = read_json(folder / 'manifest.json')
        images, _ = read_cache(folder, manifest, labels, source, source_sha, condition)
        values = score(images)
        success = clean_correct & (values['prediction'] != labels)
        stored[f'{condition}_success'] = success
        stored[f'{condition}_pred'] = values['prediction']
        audit[condition] = manifest['adv_sha256']
        for method in methods:
            raw, normal_values, cal = values[method], normal[method], calibrate[method]
            stored[f'{method}_{condition}'] = raw
            base = dict(model='aconvnet_gap128', cache_source=source, condition=condition, method=method)
            if np.any(success):
                stats, _, _ = measure(normal_values, raw, cal, cal, success)
                np.testing.assert_allclose(stats['auroc'], auc(normal_values, raw[success]), rtol=0, atol=1e-12)
                stats.update(tpr5=stats['n_hit'] / stats['n_positive'], frozen_tpr=stats['n_frozen_hit'] / stats['n_positive'],
                             frozen_fpr=stats['n_frozen_fp'] / len(labels))
            else:
                from advdetect.evaluation.metrics import calibrate_threshold
                threshold = calibrate_threshold(cal, config['detector']['target_fpr'])['threshold']
                stats = dict(n_clean=len(labels), n_positive=0, auroc=None, auroc_all=auc(normal_values, raw),
                             n_hit=0, n_frozen_hit=0, n_fp=None, n_frozen_fp=int((normal_values > threshold).sum()),
                             n_old_fp=int((normal_values > threshold).sum()), matched_threshold=None,
                             frozen_threshold=threshold, tpr5=None, frozen_tpr=None,
                             frozen_fpr=float((normal_values > threshold).mean()))
            results.append({**base, **stats})
        print(f'{condition}: scored by four detectors, {success.sum()} positive samples', flush=True)
    write_rows(output / 'metrics.csv', results)
    np.savez_compressed(output / 'scores.npz', **stored)
    save_json(output / 'audit.json', dict(clean_correct=int(clean_correct.sum()), n_test=len(labels), layers=layers,
        checkpoint_sha256=sha256_file(checkpoint), source_checkpoint_sha256=source_sha, dataset_sha256=digest,
        split_sha256=sha256_file(source_run / 'split_manifest.json'), cache_sha256=audit,
        lr_selection=lr_history, seconds=perf_counter() - start))
    return len(results)


def report_scene_folds(config, output):
    source = config['aconvnet_replay']['cache_source']
    split = resolve_path(config['baseline_runs'][source]) / 'split_manifest.json'
    dataset = resolve_path(config['dataset_root']) / 'conversion_manifest.json'
    binding = read_json(output / 'audit.json')
    if binding['split_sha256'] != sha256_file(split) or binding['dataset_sha256'] != sha256_file(dataset):
        raise ValueError('Report split or data differs from the stored evaluation')
    scenes_by_path = {row['output']: row['parent_scene'] for row in read_json(dataset)['records']}
    test_rows = read_json(split)['test']
    scenes = np.array([scenes_by_path[row['path']] for row in test_rows])
    rows = []
    with np.load(output / 'scores.npz', allow_pickle=False) as saved:
        labels = saved['labels']
        np.testing.assert_array_equal(labels, [row['label'] for row in test_rows])
        partitions = list(folds(labels, scenes, config['selection_rules']))
        np.testing.assert_array_equal(np.sort(np.concatenate([test for _, _, test, _ in partitions])),
                                      np.arange(len(labels)))
        for condition in binding['cache_sha256']:
            for method in ('CSRD', 'FS', 'MD', 'LR'):
                normal, changed = saved[f'{method}_clean'], saved[f'{method}_{condition}']
                success, old_cal = saved[f'{condition}_success'], saved[f'{method}_calibration']
                for fold, (_, cal, test, _) in enumerate(partitions):
                    stats, _, _ = measure(normal[test], changed[test], normal[cal], old_cal, success[test])
                    rows.append(dict(model='aconvnet_gap128', budget='baseline', suite='transfer',
                                     method=method, fold=fold, condition=condition, **stats))
    write_rows(output / 'scene_folds.csv', rows)
    by_condition, _, _, _ = summarize(rows)
    write_rows(output / 'scene_summary.csv', by_condition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    config = load_config(parser.parse_args().config)
    output = create_run(config, 'mstar-aconvnet-gap128-replay')
    print(f'RUN_DIR={output}', flush=True)
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            rows = run(config, output)
            report_scene_folds(config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', rows=rows)


if __name__ == '__main__':
    main()
