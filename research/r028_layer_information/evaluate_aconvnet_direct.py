"""Evaluate detectors on attacks generated against the 128-pixel A-ConvNet."""
from __future__ import annotations

import argparse
from time import perf_counter, sleep

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluate_aconvnet_replay import fit_csrd
from evaluate_baselines_six_attacks import restore_detectors
from evaluate_six_attacks import (
    auc, choose_device, create_run, finish_run, folds, load_config, measure,
    read_cache, read_json, resolve_path, save_json, sha256_file, summarize, write_rows,
)
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.models.mstar import MstarClassifier
from research.r015_sar_benchmark.comparison import FeatureView
from scripts.studies.sar_benchmark.evaluate_detectors import fit_detectors, score
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


DEFAULT = 'configs/experiments/studies/sar_benchmark/mstar_v3_aconvnet_direct_detectors.yaml'


def run(config, output):
    started = perf_counter()
    device = choose_device(config['device'])
    root, classes, train, train_labels, train_rows = read_data({**config, 'split': 'train'})
    _, val_classes, validation, val_labels, val_rows = read_data({**config, 'split': 'val'})
    _, test_classes, test, labels, test_rows = read_data({**config, 'split': 'test'})
    split_path = resolve_path(config['split_reference'])
    split = read_json(split_path)
    if (classes != val_classes or classes != test_classes or train_rows != split['train'] or
            test_rows != split['test'] or
            sorted(split['selection'] + split['calibration'], key=lambda row: row['id']) != val_rows):
        raise ValueError('Dataset and previous comparison splits differ')
    name = next(iter(config['checkpoints']))
    checkpoint = resolve_path(config['checkpoints'][name])
    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    validate_classifier_dataset(payload, root)
    if payload['architecture'] != config.get('expected_architecture', 'aconvnet_gap128_gray_mstar') or payload['image_size'] != 128:
        raise ValueError('Expected the configured full-image 128-pixel classifier')
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if model.classes != classes:
        raise ValueError('Classifier class order differs')
    view = FeatureView(model, config['features'][name]).eval()
    selection = [row['id'] for row in split['selection']]
    calibration = [row['id'] for row in split['calibration']]
    torch.manual_seed(config['seed'])
    if config.get('fitted_state'):
        state_path = resolve_path(config['fitted_state'])
        if sha256_file(state_path) != config['fitted_state_sha256']:
            raise ValueError('Stored detector state differs from the fitted experiment')
        state = torch.load(state_path, map_location='cpu', weights_only=True, mmap=True)
        fitted = restore_detectors(view, state, config, split)
        print('Restored the independently fitted baselines', flush=True)
    else:
        print('Fitting independent baselines on training and development samples', flush=True)
        fitted = fit_detectors(view, (train.to(device), train_labels, validation[selection].to(device),
                                     val_labels[selection]), config, output)
    csrd, layers, refs = fit_csrd(model, train, train_labels, config['aconvnet_replay'], config,
                                  config['information'], device)
    print(f'CSRD selected {layers}; feature widths {config["aconvnet_replay"]["widths"]}', flush=True)

    @torch.no_grad()
    def score_batches(images):
        predictions, buckets = [], {name: [] for name in config['methods']}
        batch_size = config['batch_size']
        for offset in range(0, len(images), batch_size):
            batch = images[offset:offset + batch_size]
            batch = (batch if torch.is_tensor(batch) else torch.from_numpy(batch.copy())).to(
                device, memory_format=torch.channels_last)
            pred, values = score(view, batch, fitted, config)
            predictions.append(pred)
            for method, value in values.items():
                buckets[method].append(value)
        prediction = np.concatenate(predictions)
        buckets = {method: np.concatenate(values) for method, values in buckets.items()}
        buckets['CSRD'] = csrd(images, prediction)
        return prediction, buckets

    clean_pred, normal = score_batches(test)
    cal_pred, old_cal = score_batches(validation[calibration])
    labels = labels.numpy()
    clean_correct = clean_pred == labels
    cache = resolve_path(config['evaluation_cache'])
    cache_info = read_json(cache / 'inputs.json')
    dataset_sha = sha256_file(root / 'conversion_manifest.json')
    checkpoint_sha = sha256_file(checkpoint)
    if (cache_info['split'] != 'test' or
            cache_info['samples'] != test_rows or cache_info['class_names'] != classes or
            cache_info['conversion_manifest_sha256'] != dataset_sha or
            cache_info['checkpoint_sha256'][name] != checkpoint_sha):
        raise ValueError('Attack cache was not generated from this classifier and test split')
    scene_map = {row['output']: row['parent_scene'] for row in read_json(root / 'conversion_manifest.json')['records']}
    scenes = np.array([scene_map[row['path']] for row in test_rows])
    partitions = list(folds(labels, scenes, config['selection_rules']))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, _, test, _ in partitions])), np.arange(len(labels)))
    methods = ['CSRD', *config['methods']]
    arrays = dict(labels=labels, scenes=scenes, clean_pred=clean_pred, reference_ids=refs.numpy(),
                  **{f'{m}_clean': normal[m] for m in methods}, **{f'{m}_cal17': old_cal[m] for m in methods})
    rows, audits = [], {}
    conditions = [f'{attack}_{pixels}_255' for attack in ('pgd', 'autoattack', 'fgsm', 'bim') for pixels in (4, 8)]
    conditions += ['deepfool', 'cw']
    for condition in conditions:
        folder = cache / name / condition
        while not (folder / 'manifest.json').is_file():
            status = read_json(cache / 'metadata.json')['status']
            if status in ('failed', 'complete'):
                raise RuntimeError(f'Attack generation {status} before {condition} was available')
            print(f'Waiting for {condition} attack cache', flush=True)
            sleep(30)
        manifest = read_json(folder / 'manifest.json')
        images, cached_pred = read_cache(folder, manifest, labels, name, checkpoint_sha, condition)
        predicted, values = score_batches(images)
        success = clean_correct & (predicted != labels)
        arrays[f'{condition}_pred'] = predicted
        arrays[f'{condition}_success'] = success
        audits[condition] = dict(image_sha256=manifest['adv_sha256'],
                                 cache_prediction_differences=int((cached_pred != predicted).sum()),
                                 success=int(success.sum()))
        for method in methods:
            arrays[f'{method}_{condition}'] = values[method]
            for fold, (_, cal, test_ids, _) in enumerate(partitions):
                eligible = success[test_ids]
                if not eligible.any():
                    raise ValueError(f'No successful samples for {condition} fold {fold}')
                stats, _, _ = measure(normal[method][test_ids], values[method][test_ids], normal[method][cal],
                                       old_cal[method], eligible)
                np.testing.assert_allclose(stats['auroc'], auc(normal[method][test_ids], values[method][test_ids][eligible]),
                                           rtol=0, atol=1e-12)
                rows.append(dict(model=name, budget='direct', suite='six_attacks', method=method, fold=fold,
                                 repeat=0, condition=condition, **stats))
        by_condition, by_model, _, _ = summarize(rows)
        write_rows(output / 'metrics.csv', rows)
        write_rows(output / 'by_condition.csv', by_condition)
        write_rows(output / 'by_model.csv', by_model)
        print(f'{condition}: scored {len(methods)} detectors, {success.sum()} successful', flush=True)
    np.savez_compressed(output / 'scores.npz', **arrays)
    save_json(output / 'audit.json', dict(checkpoint_sha256=checkpoint_sha, dataset_sha256=dataset_sha,
              split_sha256=sha256_file(split_path), clean_correct=int(clean_correct.sum()), layers=layers,
              widths=config['aconvnet_replay']['widths'], csrd_references=refs.tolist(),
              clean_predictions_sha256=sha256_file(output / 'scores.npz'), conditions=audits,
              elapsed_seconds=perf_counter() - started))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    config = load_config(parser.parse_args().config)
    output = create_run(config, 'mstar-aconvnet-direct-detectors')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(config['selection_rules']['cpu_threads'])
    try:
        with threadpool_limits(limits=config['selection_rules']['cpu_threads']):
            count = run(config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', rows=count)


if __name__ == '__main__':
    main()
