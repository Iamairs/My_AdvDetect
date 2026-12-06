"""Score fixed, automatically discovered, and random layouts on frozen MSTAR data."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'research/r029_selection_rules'))

from extract import (Point, choose_device, create_run, finish_run, load_config, prior_run,
                     read_json, resolve_path, save_json, sha256_file)
from score import Bank, fit_scores, fit_transform, transform
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.models.mstar import MstarClassifier


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_global_benchmark.yaml'


def extra_features(config, model_name, inputs, source, conditions=None):
    settings = config['global_benchmark']
    cache = resolve_path(settings['additional_cache'])
    rows = [r for r in read_json(cache / 'summary.json') if r['model'] == model_name]
    if not rows:
        return {}, {}, {}, {}
    root = resolve_path(config['dataset_root'])
    baseline = resolve_path(config['baseline_runs'][model_name])
    main_split = read_json(baseline / 'split_manifest.json')
    binding = read_json(cache / 'inputs.json')
    if (read_json(cache / 'metadata.json')['status'] != 'complete' or binding['split'] != 'test'
            or binding['samples'] != main_split['test'] or binding['class_names'] != inputs['classes']
            or binding['conversion_manifest_sha256'] != inputs['dataset_sha256']
            or sha256_file(root / 'conversion_manifest.json') != inputs['dataset_sha256']
            or sha256_file(baseline / 'split_manifest.json') != inputs['split_sha256']):
        raise ValueError('Additional evaluation cache has a different data binding')
    baseline_config = load_config(baseline / 'config.yaml')
    checkpoint = resolve_path(config['checkpoint_dir']) / Path(baseline_config['checkpoints'][model_name]).name
    if sha256_file(checkpoint) != inputs['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the original feature run')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    validate_classifier_dataset(payload, root)
    device = choose_device(config['device'])
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if model.classes != inputs['classes']:
        raise ValueError('Model class order differs')
    known = {r['attack']['name'] if r['epsilon_pixels'] is None else
             f"{r['attack']['name']}_{r['epsilon_pixels']}_255": r for r in rows}
    taps = [Point(name, 'existing') for name in dict.fromkeys(inputs['blocks'] + inputs['fixed'])]
    labels = source['test_y']
    clean = source['normal__prediction']
    feature_data, predictions, replayed, identities = {}, {}, {}, {}
    for condition in conditions if conditions is not None else settings['additional_conditions']:
        row = known[condition]
        folder = cache / model_name / condition
        images, scores = folder / 'adv_images.npy', folder / 'scores.npz'
        if (row['checkpoint_sha256'] != inputs['checkpoint_sha256']
                or sha256_file(images) != row['adv_sha256'] or sha256_file(scores) != row['scores_sha256']):
            raise ValueError(f'Changed cached data or checkpoint for {model_name}/{condition}')
        with np.load(scores, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored['labels'], labels)
            np.testing.assert_array_equal(stored['sample_ids'], np.arange(len(labels)))
            clean_differences = int(np.count_nonzero(stored['clean_predictions'] != clean))
            predictions[condition] = stored['adv_predictions']
        data = np.load(images, mmap_mode='r', allow_pickle=False)
        if data.shape != tuple(row['shape']) or len(data) != len(labels) or data.dtype != np.float32:
            raise ValueError(f'Unexpected cache layout {folder}')
        batch = config['feature_batch_size']
        logits, features = prior_run.capture(
            model, taps, (torch.from_numpy(data[i:i + batch].copy()) for i in range(0, len(data), batch)), device,
        )
        feature_data[condition] = {tap.path: value for tap, value in zip(taps, features, strict=True)}
        for name, values in feature_data[condition].items():
            if values.shape != (len(labels), inputs['widths'][name]):
                raise ValueError(f'Feature dimensions changed for {name}')
        replayed[condition] = logits.argmax(axis=1)
        changed = replayed[condition] != predictions[condition]
        top = np.sort(logits[changed], axis=1)[:, -2:]
        margins = np.diff(top, axis=1).ravel()
        identities[condition] = dict(adv_sha256=row['adv_sha256'], scores_sha256=row['scores_sha256'],
                                     clean_prediction_differences=clean_differences,
                                     prediction_differences=int(changed.sum()),
                                     median_changed_logit_gap=float(np.median(margins)) if len(margins) else None)
    return feature_data, predictions, replayed, identities


def random_bank(blocks, widths, budget, size, limit, rng):
    layouts = [tuple(sorted(parts)) for parts in combinations(blocks, size)
               if budget % size == 0 and min(widths[key] for key in parts) >= budget // size]
    if not layouts:
        raise ValueError(f'No feasible random layout for {budget=} and {size=}')
    return [layouts[i] for i in rng.choice(len(layouts), min(limit, len(layouts)), replace=False)]


def score_model(output, config, name):
    start = perf_counter()
    policy = config['global_benchmark']
    benchmark = resolve_path(policy['source_run'])
    inputs = read_json(benchmark / f'{name}_inputs.json')
    previous = read_json(benchmark / f'{name}_candidate_lock.json')
    roles = ('cal17', 'normal', *inputs['conditions'])
    with np.load(benchmark / f'{name}_features.npz', allow_pickle=False) as data:
        refs = data['refs']
        frozen_predictions = {role: data[f'{role}__prediction'] for role in roles}
        additional, extra_predictions, _, identities = extra_features(config, name, inputs, data)
        predictions = {**frozen_predictions, **extra_predictions}
        classes = np.concatenate(list(predictions.values()))
        offsets = np.cumsum([len(values) for values in predictions.values()])[:-1]
        train, query = {}, {}
        for key in dict.fromkeys(inputs['blocks'] + inputs['fixed']):
            raw = torch.from_numpy(data[f'train__{key}'])
            fitted = fit_transform(raw, max(config['selection_rules']['budgets']))
            train[key] = transform(raw, fitted).numpy()
            parts = [torch.from_numpy(data[f'{role}__{key}']) for role in roles]
            parts += [features[key] for features in additional.values()]
            query[key] = np.concatenate([transform(values, fitted).numpy() for values in parts])
        scores = dict(scenes=data['scenes'], labels=data['test_y'],
                      **{f'{role}_pred': values for role, values in predictions.items()})
    recipes = {}
    for budget in config['selection_rules']['budgets']:
        base = previous['budgets'][str(budget)]
        layouts = [tuple(names) for names in base['layouts']]
        auto = sorted(set(base['members']['boundary']) | set(base['members']['uniform']))
        original = layouts[base['control']['fixed']]
        rng = np.random.default_rng(policy['random_seed'])
        banks = {str(k): random_bank(inputs['blocks'], inputs['widths'], budget, k,
                                     policy['random_layouts_per_size'], rng)
                 for k in range(1, config['selection_rules']['maximum_layers'] + 1)}
        automatic = [layouts[idx] for idx in auto]
        universe = list(dict.fromkeys([original, *automatic, *(item for bank in banks.values() for item in bank)]))
        recipes[str(budget)] = dict(layouts=universe, fixed=0, auto=[universe.index(x) for x in automatic],
                                    random={k: [universe.index(x) for x in items] for k, items in banks.items()})
        print(f'{name} / {budget}: {len(universe)} layouts, {len(predictions) - 2} conditions', flush=True)
        values = []
        detector = config['detector']
        for combo in universe:
            width = budget // len(combo)
            bank = np.concatenate([train[layer][refs, :width] for layer in combo], axis=2)
            points = np.concatenate([query[layer][:, :width] for layer in combo], axis=1)
            fitted = Bank.fit(bank, detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)
            result, _ = fit_scores(fitted, points, classes, width, config['solver_batch_size'], rescore=False)
            values.append(result['value'])
        for role, item in zip(predictions, np.split(np.stack(values), offsets, axis=1), strict=True):
            scores[f'{budget}_{role}'] = item
    np.savez_compressed(output / f'{name}_scores.npz', **scores)
    save_json(output / f'{name}_layouts.json', dict(
        conditions=list(predictions)[2:], budgets=recipes, additional=identities,
        original_conditions=inputs['conditions'], source_feature_inputs=inputs, scoring_seconds=perf_counter() - start,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument('--config', default=DEFAULT)
    entry.add_argument('--resume')
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    if args.resume:
        if args.models:
            parser.error('--models applies only to a fresh run')
        output = resolve_path(args.resume)
        config = load_config(output / 'config.yaml')
    else:
        config = load_config(args.config)
        config['run_models'] = args.models or list(config['baseline_runs'])
        output = create_run(config, 'mstar-csrd-global-benchmark')
    print(f'RUN_DIR={output}', flush=True)
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            for name in config['run_models']:
                if args.resume and all((output / f'{name}_{suffix}').is_file() for suffix in ('scores.npz', 'layouts.json')):
                    continue
                score_model(output, config, name)
    except Exception as error:
        finish_run(output, 'failed', stage='scoring', error=str(error))
        raise
    finish_run(output, 'scores_complete')


if __name__ == '__main__':
    main()
