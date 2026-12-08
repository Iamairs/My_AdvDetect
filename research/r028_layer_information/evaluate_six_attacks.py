"""Evaluate the frozen 96-dimensional spatial CSRD using existing MSTAR caches."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from improve_anchors import (
    Bank, auc, create_run, finish_run, fit_scores, fit_transform, folds, load_config, measure,
    prior_run, read_json, resolve_path, save_json, spatial_grid, summarize, transform, write_rows,
)
from research.r024_csrd_model_discovery.discover import pool
from research.r028_layer_information.extract import Capture, choose_device, load_benchmark, sha256_file


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_six_attacks.yaml'


class ScoreCapture(Capture):
    def view(self, name, tensor, full_maps):
        values = super().view(name, tensor, full_maps) if name in self.anchors else {}
        values['gap'] = pool(tensor, self.prefix, channels_last=self.swin)
        return values


def frozen_detector(config, info, layers, pooled, grids):
    widths = config['anchor_improvements']['layouts']['balanced32']
    spatial = config['anchor_improvements']['spatial_width']
    grid = config['anchor_improvements']['small_grid']
    original_grid = info['spatial_grid']
    max_width = max(*config['selection_rules']['budgets'],
                    *(max(layout) for layout in config['anchor_improvements']['layouts'].values()))
    shallow = layers[0]
    grid_key = f'grid__{shallow}'
    train_grid = torch.from_numpy(spatial_grid(grids[f'train__{grid_key}'], original_grid, grid))
    grid_fit = fit_transform(train_grid, spatial)
    gap_widths = [widths[0] - spatial, *widths[1:]]
    raw_train = [torch.from_numpy(pooled[f'train__{layer}']) for layer in layers]
    gap_fit = [fit_transform(raw, max_width) for raw in raw_train]

    def encode(gap_values, spatial_values):
        parts = [transform(torch.from_numpy(values), fit)[:, :width].numpy()
                 for values, fit, width in zip(gap_values, gap_fit, gap_widths, strict=True)]
        spatial_raw = torch.from_numpy(spatial_grid(spatial_values, original_grid, grid))
        parts[0] = np.concatenate([parts[0], transform(spatial_raw, grid_fit).numpy()], axis=1)
        scale = np.sqrt(sum(widths) / (len(widths) * np.asarray(widths)))
        return np.concatenate([part * factor for part, factor in zip(parts, scale, strict=True)], axis=1)

    references = pooled['refs']
    np.testing.assert_array_equal(references, grids['references'])
    train = encode([x.numpy() for x in raw_train], grids[f'train__{grid_key}'])
    settings = config['detector']
    bank = Bank.fit(train[references], settings['eta'], settings['gap_limit'], prior_run.CertifiedSimplexQP)

    def score(points, prediction):
        values, _ = fit_scores(bank, points, prediction, widths[0], config['solver_batch_size'], rescore=False)
        return values['value']

    cal = encode([pooled[f'cal17__{layer}'] for layer in layers], grids[f'calibration__{grid_key}'])
    return encode, score, score(cal, pooled['cal17__prediction'])


def read_cache(folder, manifest, labels, model_name, model_sha, condition):
    if manifest['model'] != model_name or manifest['checkpoint_sha256'] != model_sha:
        raise ValueError(f'Classifier binding differs for {folder}')
    attack = manifest['attack']['name']
    budget = manifest['epsilon_pixels']
    name = attack if budget is None else f'{attack}_{budget}_255'
    if name != condition:
        raise ValueError(f'Condition differs from its manifest for {folder}')
    images, predictions = folder / 'adv_images.npy', folder / 'scores.npz'
    if sha256_file(images) != manifest['adv_sha256'] or sha256_file(predictions) != manifest['scores_sha256']:
        raise ValueError(f'Cache contents differ from the manifest for {folder}')
    with np.load(predictions, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['labels'], labels)
        np.testing.assert_array_equal(stored['sample_ids'], np.arange(len(labels)))
        cached = stored['adv_predictions']
    data = np.load(images, mmap_mode='r', allow_pickle=False)
    if data.shape != tuple(manifest['shape']) or len(data) != len(labels) or data.dtype != np.float32:
        raise ValueError(f'Unexpected cache layout for {folder}')
    return data, cached


def score_model(config, output, name):
    start = perf_counter()
    settings = config['six_attacks']
    frozen_run = resolve_path(settings['frozen_run'])
    pooled_run = resolve_path(config['spaced_blocks']['feature_run'])
    spatial_run = resolve_path(config['spaced_blocks']['three_block_run'])
    inputs = read_json(pooled_run / f'{name}_inputs.json')
    layers = read_json(frozen_run / f'{name}_choices.json')['picks']['cka_mid']
    info = load_config(spatial_run / 'config.yaml')['information']
    grids_meta = read_json(spatial_run / f'{name}_layers.json')
    device = choose_device(config['device'])
    previous, baseline, split, checkpoint, model, _, clean, labels, groups = load_benchmark(config, name, device)
    model_sha = sha256_file(checkpoint)
    dataset_sha = sha256_file(resolve_path(config['dataset_root']) / 'conversion_manifest.json')
    reference_sha = sha256_file(previous / name / 'detectors.pt')
    if (layers[0] != grids_meta['anchors']['early'] or
            inputs['reference_state_sha256'] != reference_sha or grids_meta['reference_state_sha256'] != reference_sha or
            inputs['checkpoint_sha256'] != model_sha or grids_meta['checkpoint_sha256'] != model_sha or
            inputs['dataset_sha256'] != dataset_sha or inputs['split_sha256'] != sha256_file(previous / 'split_manifest.json')):
        raise ValueError('Frozen model, data, features, or references differ')
    standard = [g[0] for g in groups]
    if standard != inputs['conditions'] or standard != grids_meta['conditions']:
        raise ValueError('Standard conditions differ from the frozen run')
    standard_root, extra_root = map(resolve_path, (baseline['evaluation_cache'], settings['extra_cache']))
    for root in (standard_root, extra_root):
        binding = read_json(root / 'inputs.json')
        if (read_json(root / 'metadata.json')['status'] != 'complete' or binding['split'] != 'test' or
                binding['samples'] != split['test'] or binding['class_names'] != model.classes or
                binding['conversion_manifest_sha256'] != dataset_sha):
            raise ValueError(f'Unexpected dataset binding for {root}')

    with (np.load(pooled_run / f'{name}_features.npz', allow_pickle=False) as pooled,
          np.load(spatial_run / f'{name}_features.npz', allow_pickle=False) as grids):
        np.testing.assert_array_equal(labels, pooled['test_y'])
        np.testing.assert_array_equal(labels, grids['test_labels'])
        scenes = pooled['scenes']
        original_predictions = {role: pooled[f'{role}__prediction'] for role in ['normal', *standard]}
        encode, score, cal17 = frozen_detector(config, info, layers, pooled, grids)
    with np.load(frozen_run / f'{name}_scores.npz', allow_pickle=False) as archived:
        np.testing.assert_allclose(cal17, archived['cka_mid_shallow_grid_0_cal17'], rtol=0, atol=1e-9)
        original_scores = {role: archived[f'cka_mid_shallow_grid_0_{role}'] for role in ['normal', *standard]}

    capturer = ScoreCapture(model, layers, layers[:1], info, device)

    def evaluate(images):
        values, predicted = capturer.collect(images, config['feature_batch_size'], False)
        points = encode([values[f'gap__{layer}'] for layer in layers], values[f'grid__{layers[0]}'])
        return score(points, predicted), predicted

    def replay_error(role, scores, predictions):
        same = predictions == original_predictions[role]
        diff = np.abs(scores[same] - original_scores[role][same])
        np.testing.assert_allclose(diff, 0, rtol=0, atol=5e-4, err_msg=f'{name}/{role}')
        return float(diff.max())

    clean_scores, clean_pred = evaluate(clean)
    correct = clean_pred == labels
    audit = dict(checkpoint_sha256=model_sha, dataset_sha256=dataset_sha, reference_sha256=reference_sha,
                 layers=layers, clean_correct=int(correct.sum()),
                 clean_replay_differences=int((clean_pred != original_predictions['normal']).sum()),
                 clean_score_replay_max_error=replay_error('normal', clean_scores, clean_pred), conditions={})
    conditions = [(standard_root, c) for c in standard] + [(extra_root, c) for c in settings['extra_conditions']]
    partitions = list(folds(labels, scenes, config['selection_rules']))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, _, test, _ in partitions])), np.arange(len(labels)))
    store = dict(labels=labels, scenes=scenes, clean=clean_scores, clean_pred=clean_pred, cal17=cal17)
    rows = []
    for root, condition in conditions:
        folder = root / name / condition
        manifest = read_json(folder / 'manifest.json')
        inputs, cached = read_cache(folder, manifest, labels, name, model_sha, condition)
        changed, predicted = evaluate(inputs)
        success = correct & (predicted != labels)
        audit['conditions'][condition] = dict(success=int(success.sum()),
            cache_prediction_differences=int((predicted != cached).sum()), image_sha256=manifest['adv_sha256'],
            cached_prediction_sha256=manifest['scores_sha256'])
        if condition in original_scores:
            audit['conditions'][condition]['score_replay_max_error'] = replay_error(condition, changed, predicted)
        hit, hit_frozen = np.zeros(len(labels), dtype=bool), np.zeros(len(labels), dtype=bool)
        for fold, (_, cal, test, _) in enumerate(partitions):
            stats, hit[test], hit_frozen[test] = measure(clean_scores[test], changed[test], clean_scores[cal],
                                                       cal17, success[test])
            area = auc(clean_scores[test], changed[test][success[test]])
            np.testing.assert_allclose(stats['auroc'], area, rtol=0, atol=1e-12)
            rows.append(dict(model=name, budget='96', suite='six_attacks', method='cka_mid_24_8', fold=fold,
                             repeat=0, condition=condition, **stats))
        for key, value in dict(score=changed, pred=predicted, cached_pred=cached, success=success,
                               hit=hit, frozen_hit=hit_frozen).items():
            store[f'{condition}_{key}'] = value
        print(f'{name} / {condition}: {success.sum()} successful, {hit.sum()} detected at 5% FPR', flush=True)
    audit['seconds'] = perf_counter() - start
    np.savez_compressed(output / f'{name}_scores.npz', **store)
    save_json(output / f'{name}_audit.json', audit)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    output = create_run(config, 'mstar-csrd-six-attacks')
    print(f'RUN_DIR={output}', flush=True)
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    rows = []
    try:
        with threadpool_limits(limits=threads):
            for name in config['six_attacks']['models']:
                rows.extend(score_model(config, output, name))
                by_condition, by_model, _, _ = summarize(rows)
                write_rows(output / 'metrics.csv', rows)
                write_rows(output / 'by_condition.csv', by_condition)
                write_rows(output / 'by_model.csv', by_model)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', rows=len(rows), conditions=len(by_condition))


if __name__ == '__main__':
    main()
