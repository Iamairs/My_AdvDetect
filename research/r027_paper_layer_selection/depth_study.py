"""Compare early, middle and late CSRD feature blocks at matched dimensions."""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from compare import (
    Bank, calibrate_threshold, capture, choose_device, create_run, finish_run, fit_scores,
    fit_transform, load_benchmark, load_config, prior_run, read_data, resolve_path, save_json,
    sha256_file, summarize, transform, write_csv,
)


def layouts(candidates, fixed, config):
    if len(candidates) < 7 or len(fixed) != 3:
        raise ValueError('Expected an ordered network with at least seven blocks and a three-stage baseline')
    width = config['width_per_layer']
    budget = config['controlled_total_width']
    if budget != 3 * width or budget % 2:
        raise ValueError('The matched feature budget must be divisible by two and equal to three block widths')
    mid = (len(candidates) - 3) // 2
    spread = [candidates[i] for i in np.linspace(len(candidates) // 2, len(candidates) - 1, 3).round().astype(int)]
    return {
        'fixed': (fixed, width),
        'early_three': (candidates[:3], width),
        'middle_three': (candidates[mid:mid + 3], width),
        'late_three': (candidates[-3:], width),
        'late_skip_last': (candidates[-4:-1], width),
        'late_spread': (spread, width),
        'late_one_equal_total': (candidates[-1:], budget),
        'late_two_equal_total': (candidates[-2:], budget // 2),
        'late_one_equal_per_layer': (candidates[-1:], width),
        'late_two_equal_per_layer': (candidates[-2:], width),
    }


def run_model(name, config, output):
    device = choose_device(config['device'])
    previous, baseline, manifest, checkpoint, model, val, test, labels, groups = load_benchmark(config, name, device)
    _, classes, train, train_labels, records = read_data({**baseline, 'split': 'train'})
    if records != manifest['train']:
        raise ValueError('Reference training split differs')
    fixed = [baseline['features'][name]['stages'][i - 1] for i in baseline['csrd']['stages']]
    candidates = [point.path for point in prior_run.discover(model, train[:2].to(device), len(classes)) if not point.pre]
    choices = layouts(candidates, fixed, config['depth_study'])
    taps = tuple(dict.fromkeys(layer for selected, _ in choices.values() for layer in selected))
    checkpoint_state = previous / name / 'detectors.pt'
    references = torch.load(checkpoint_state, map_location='cpu', weights_only=True, mmap=True)['CSRD']['reference_ids']
    settings = config['detector']
    if references.shape != (len(classes), settings['reference_count']) or not torch.equal(
        train_labels[references], torch.arange(len(classes)).unsqueeze(-1).expand_as(references),
    ):
        raise ValueError('Reference identity count or class changed')
    calibration_ids = [row['id'] for row in manifest['calibration']]
    save_json(output / f'{name}_locked_layouts.json', dict(
        candidates=candidates, layouts=choices, calibration_ids=calibration_ids,
        reference_state_sha256=sha256_file(checkpoint_state), checkpoint_sha256=sha256_file(checkpoint),
        split_sha256=sha256_file(previous / 'split_manifest.json'), evaluation_cache=baseline['evaluation_cache'],
    ))

    batch = config['feature_batch_size']
    _, normal_fit, _, _ = capture(model, taps, (), train, batch, device)
    calibration_replay, calibration_features, _, _ = capture(model, taps, (), val[calibration_ids], batch, device)
    clean_replay, clean_features, _, _ = capture(model, taps, (), test, batch, device)
    with np.load(previous / name / 'clean_scores.npz', allow_pickle=False) as archived:
        calibration_pred = archived['calibration_predictions']
    clean_pred = groups[0][2]
    features = [calibration_features, clean_features]
    predictions = [calibration_pred, clean_pred]
    conditions = []
    replay = dict(calibration=int((calibration_replay != calibration_pred).sum()),
                  clean=int((clean_replay != clean_pred).sum()))
    for condition, filename, expected_clean, expected_adv in groups:
        print(f'{name}: extracting {condition}', flush=True)
        np.testing.assert_array_equal(clean_pred, expected_clean)
        images = np.load(filename, mmap_mode='r', allow_pickle=False)
        local, view, _, _ = capture(model, taps, (), images, batch, device)
        replay[condition] = int((local != expected_adv).sum())
        conditions.append(condition)
        features.append(view)
        predictions.append(expected_adv)
    bounds = np.cumsum([len(values) for values in predictions])[:-1]
    combined_predictions = np.concatenate(predictions)

    @lru_cache(maxsize=None)
    def coordinates(layer, width):
        pca = fit_transform(normal_fit[layer], width)
        if pca['std'].size(0) != width:
            raise ValueError(f'{layer} has fewer than {width} components')
        bank = transform(normal_fit[layer], pca)[references].numpy()
        projected = np.concatenate([transform(block[layer], pca).numpy() for block in features])
        return bank, projected

    rows = []
    scores = dict(labels=labels, clean_predictions=clean_pred)
    scores.update({f'{condition}_predictions': values for condition, values in zip(conditions, predictions[2:], strict=True)})
    for method, (layers, width) in choices.items():
        bank, query = zip(*(coordinates(layer, width) for layer in layers), strict=True)
        fitted = Bank.fit(np.concatenate(bank, axis=2), settings['eta'], settings['gap_limit'],
                          prior_run.CertifiedSimplexQP)
        values, _ = fit_scores(fitted, np.concatenate(query, axis=1), combined_predictions, width,
                               config['solver_batch_size'], rescore=False)
        normal, clean, *changed = np.split(values['value'], bounds)
        threshold = calibrate_threshold(normal, settings['target_fpr'])
        scores.update({f'{method}_calibration': normal, f'{method}_clean': clean})
        for condition, adv, predicted in zip(conditions, changed, predictions[2:], strict=True):
            scores[f'{method}_{condition}'] = adv
            metrics = summarize(name, method, condition, clean, adv, clean_pred, predicted, labels, threshold)
            rows.append(dict(layers=' | '.join(layers), width_per_layer=width, total_width=width * len(layers),
                             **metrics))
    np.savez_compressed(output / f'{name}_scores.npz', **scores)
    save_json(output / f'{name}_replay.json', replay)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_csrd_feature_depth.yaml')
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    config = load_config(args.config)
    config['checkpoint_dir'] = 'checkpoints/classifiers/mstar'
    config['run_models'] = args.models or list(config['baseline_runs'])
    output = create_run(config, 'mstar-csrd-feature-depth')
    print(f'RUN_DIR={output}', flush=True)
    threads = config['depth_study']['cpu_threads']
    torch.set_num_threads(threads)
    rows = []
    try:
        with threadpool_limits(limits=threads):
            for name in config['run_models']:
                rows.extend(run_model(name, config, output))
                save_json(output / 'metrics.json', rows)
                write_csv(output / 'metrics.csv', rows)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
