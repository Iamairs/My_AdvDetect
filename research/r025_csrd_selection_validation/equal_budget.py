"""Separate dimensionality loss from shared fitting and layer score aggregation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
import sys

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch
import yaml

from diagnose import ROOT, empirical_rate, read_json, read_csv, write_csv
import geometry as geometry_study

sys.path.insert(0, str(ROOT / 'research/r024_csrd_model_discovery'))
import run as prior_run

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_equal_budget.yaml'


def class_scores(train, query, labels, refs, width, blocks, cfg):
    bank = prior_run.pack([layer[refs] for layer in train], width, blocks)
    points = prior_run.pack(query, width, blocks)
    if labels is None:
        count = len(refs)
        classes = np.tile(np.arange(count), len(points))
        values, _ = prior_run.qp_score(bank, np.repeat(points, count, axis=0), classes,
                                       cfg, prior_run.CertifiedSimplexQP)
        return values.reshape(len(points), count)
    values, _ = prior_run.qp_score(bank, points, labels, cfg, prior_run.CertifiedSimplexQP)
    return values


def scale_fit(bank):
    center, high = np.quantile(np.log(np.maximum(bank, 1e-12)), [.50, .95], axis=0)
    return center, np.maximum(high - center, 1e-9)


def aggregate(arrays, scale, recipe, temperature):
    center, spread = scale
    work = (np.log(np.maximum(arrays, 1e-12)) - center) / spread
    if recipe == 'mean':
        return work.mean(axis=-1)
    if recipe == 'max':
        return work.max(axis=-1)
    if recipe == 'soft_max':
        return temperature * (logsumexp(work / temperature, axis=-1) - np.log(work.shape[-1]))
    raise ValueError(f'Unknown aggregation {recipe}')


def select(train, normal, refs, logits, labels, scenes, cfg, study, cache_normal):
    width = study['width']
    sizes = study['subset_sizes']
    order = np.argsort(-logits, axis=1, kind='stable')
    pred, runner = order[:, :2].T
    ids = np.arange(len(pred))
    gap = logits[ids, pred] - logits[ids, runner]
    splits = list(StratifiedGroupKFold(cfg['normal_folds'], shuffle=True, random_state=cfg['seed']).split(ids, labels, scenes))
    dimensions = sorted({width // size for size in sizes})
    if any(width % size for size in sizes):
        raise ValueError('Equal feature budgets require exactly divisible dimensions')
    blocks = {dimension: [i for i, x in enumerate(train) if x.shape[1] >= dimension] for dimension in dimensions}
    cube = {(dimension, index): class_scores(train, normal, None, refs, dimension, (index,), cfg)
            for dimension in dimensions for index in blocks[dimension]}
    replay = {prior_run.key(width, (index,)): values for (dim, index), values in cube.items() if dim == width}
    for key, value in replay.items():
        np.testing.assert_allclose(value, cache_normal[key], atol=2e-6, rtol=2e-6)

    records, result = [], {}
    rules = ('original', 'ambiguous', 'sweep')
    for size in sizes:
        dimension = width // size
        for layers in combinations(blocks[dimension], size):
            bank = np.stack([cube[dimension, i] for i in layers], axis=-1)
            raw_normal = bank[ids, pred]
            key = prior_run.key(width, layers)
            for fuse in (('mean',) if size == 1 else study['fusion_rules']):
                proxy = {rule: [] for rule in rules}
                for fit, check in splits:
                    scale = scale_fit(raw_normal[fit])
                    score = aggregate(bank[check], scale, fuse, study['soft_max_temperature'])
                    train_score = aggregate(raw_normal[fit], scale, fuse, study['soft_max_temperature'])
                    indices = np.arange(len(check))
                    second = score[indices, runner[check]]
                    wrong = score.copy()
                    wrong[indices, labels[check]] = np.inf
                    hardest = wrong.min(axis=1)
                    good = pred[check] == labels[check]
                    low_margin = good & (gap[check] <= np.quantile(gap[fit], study['low_margin_fraction']))
                    if not np.any(low_margin):
                        raise ValueError('No low-margin correctly classified example in development fold')

                    def tail_mean(cut, subset):
                        return ((second[subset] > cut).mean() + (hardest[subset] > cut).mean()) / 2

                    tau = empirical_rate(train_score, cfg['target_fpr'])
                    proxy['original'].append(tail_mean(tau, good))
                    proxy['ambiguous'].append(tail_mean(tau, low_margin))
                    proxy['sweep'].append(np.mean([tail_mean(empirical_rate(train_score, rate), good)
                                                    for rate in study['proxy_fprs']]))
                records.append(dict(key=key, recipe=fuse, n_layers=size,
                                    **{rule: float(np.mean(value)) for rule, value in proxy.items()},
                                    original_min_fold=float(np.min(proxy['original']))))
    for rule in rules:
        def prefer(row):
            return -row[rule], -row['original_min_fold'], row['n_layers'], row['key'], row['recipe']

        single = min((r for r in records if r['n_layers'] == 1), key=prefer)
        result[f'{rule}_single'] = [single['key'], single['recipe']]
        for recipe in study['fusion_rules']:
            best = min((r for r in records if r['recipe'] == recipe and r['n_layers'] > 1), key=prefer)
            result[f'{rule}_{recipe}'] = [best['key'], recipe]
        best = min(records, key=prefer)
        chosen = single if best[rule] <= single[rule] + study['singleton_guard'] else best
        result[f'{rule}_guarded'] = [chosen['key'], chosen['recipe']]

    clean_scales = {f'{d}/B{i+1:02}': [float(v) for v in scale_fit(values[ids, pred])]
                    for (d, i), values in cube.items()}
    return result, records, clean_scales, len(replay)


def class_validation_checks(base, files, hash_file):
    manifest = read_json(base / 'conversion_manifest.json')
    original = {item['output']: item for item in manifest['records']}
    for name, subset in files.items():
        for filepath, label in subset.dataset.samples:
            path = prior_run.Path(filepath)
            item = original[path.relative_to(base).as_posix()]
            if (hash_file(path) != item['png_sha256'] or item['model_split'] != name or
                    item['class'] != subset.classes[label]):
                raise ValueError(f'Source identity differs for {path}')
    records = [original[prior_run.Path(path).relative_to(base).as_posix()] for path, _ in files['test'].dataset.samples]
    return records, np.asarray(files['test'].targets)


def unpack(key):
    return tuple(int(x[1:]) - 1 for x in key.split('/')[1].split('+'))


def evaluate_scores(values, predictions, labels, ncal, cases, fpr):
    data = values[:, ncal:]
    tau = float(np.sort(values[0, :ncal])[int(np.ceil((ncal + 1) * (1 - fpr))) - 1])
    aligned = empirical_rate(data[0], fpr)
    neg = np.zeros(len(data[0]), dtype=bool)
    normals = data[0]
    for i, case in enumerate(cases, start=1):
        take = (predictions[0] == labels) & (predictions[i] != labels)
        positive = data[i, take]

        def auroc(x):
            return roc_auc_score(np.r_[neg, np.ones(len(x), dtype=bool)], np.r_[normals, x])

        yield dict(condition=case, n_normal=len(normals), n_success=int(take.sum()),
                   frozen_fp=int((normals > tau).sum()), matched_fp=int((normals > aligned).sum()),
                   frozen_hits=int((positive > tau).sum()), matched_hits=int((positive > aligned).sum()),
                   auroc=float(auroc(positive)), auroc_all=float(auroc(data[i])),
                   threshold=tau, matched_threshold=float(aligned))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    analyses = prior_run.config(ROOT / parser.parse_args().config)
    source = ROOT / analyses['discovery_run']
    cfg = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf-8'))
    study = analyses['equal_budget']
    geometry = analyses.get('geometry')
    split = read_json(source / 'split.json')
    dev, cal, ev = (np.asarray(split[name]) for name in ('development', 'calibration', 'evaluation'))
    identity = read_json(source / 'discovered.json')
    choices = read_json(source / 'locked_before_cache.json')['choices']
    snapshot = ROOT / cfg['source_snapshot']
    base = ROOT / cfg['dataset']
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import fit_transform, transform

    if read_json(source / 'audit.json')['lock_sha256'] != sha256_file(source / 'locked_before_cache.json'):
        raise ValueError('The baseline selection lock changed')
    run_name = 'csrd-geometry-selection' if geometry else 'csrd-equal-budget'
    if geometry and geometry.get('identity'):
        run_name = 'csrd-identity-selection'
    out = create_run({**analyses, 'output_root': str(ROOT / analyses['output_root'])}, run_name)
    print(f'RUN_DIR={out}', flush=True)
    torch.set_num_threads(4)
    device = torch.device(cfg['device'])
    datasets = {name: MstarImages(base / name) for name in ('train', 'test')}
    cases = prior_run.CASES
    stored, lock, trials = {}, {}, []
    try:
        records, labels = class_validation_checks(base, datasets, sha256_file)
        scenes = np.asarray([r['parent_scene'] for r in records])
        groups = [set(scenes[part]) for part in (dev, cal, ev)]
        if len(set.union(*groups)) != sum(map(len, groups)):
            raise ValueError('Scene leakage detected')
        for name in prior_run.MODELS:
            weights = ROOT / cfg['weights'] / cfg['checkpoints'][name]
            if sha256_file(weights) != identity[name]['checkpoint_sha256']:
                raise ValueError(f'Classifier identity differs for {name}')
            checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
            validate_classifier_dataset(checkpoint, base)
            model = MstarClassifier(checkpoint).to(device).eval()
            probes = torch.stack([datasets['train'][i][0] for i in range(2)]).to(device)
            points = prior_run.discover(model, probes, len(datasets['train'].classes))
            if [asdict(p) for p in points] != identity[name]['found']:
                raise ValueError(f'Feature paths differ for {name}')
            _, raw_train = prior_run.capture(model, points, prior_run.clean_batches(datasets['train'], cfg['batch_size']), device)
            keep, _ = prior_run.unique_representations(points, raw_train)
            points = [points[i] for i in keep]
            if [p.path for p in points] != [row['path'] for row in identity[name]['retained']]:
                raise ValueError(f'Feature deduplication differs for {name}')
            normal_logits, raw_test = prior_run.capture(model, points, prior_run.clean_batches(datasets['test'], cfg['batch_size']), device)
            with np.load(source / f'{name}_normal_scores.npz', allow_pickle=False) as normal_reference, threadpool_limits(limits=2):
                refs = normal_reference['refs']
                np.testing.assert_array_equal(labels[dev], normal_reference['labels'])
                np.testing.assert_allclose(normal_logits[dev], normal_reference['logits'], atol=2e-6, rtol=2e-6)
                vectors = [raw_train[i] for i in keep]
                transforms = [fit_transform(x, study['width']) for x in vectors]
                train, test = [[transform(x, v).numpy() for x, v in zip(part, transforms, strict=True)]
                               for part in (vectors, raw_test)]
                normal_views = [x[dev] for x in test]
                if geometry:
                    rules, rows, pools, alignment = geometry_study.select(
                        vectors, np.asarray(datasets['train'].targets), train, normal_views, refs, normal_logits[dev],
                        labels[dev], scenes[dev], cfg, study, geometry, prior_run.qp_score, prior_run.CertifiedSimplexQP)
                    lock[name] = dict(rules=rules, pools=pools, alignment=alignment)
                else:
                    rules, rows, scales, replayed = select(train, normal_views, refs, normal_logits[dev], labels[dev],
                                                          scenes[dev], cfg, study, normal_reference)
                    lock[name] = dict(rules=rules, scales=scales, replayed_singletons=replayed)
            stored[name] = (weights, points, transforms, refs, train, test, normal_logits.argmax(axis=1))
            trials.extend(dict(model=name, **r) for r in rows)
            print(f'{name}: {len(rows)} normal-only score configurations', flush=True)
            del model
        write_csv(out / 'normal_trials.csv', trials)
        save_json(out / 'locked_before_cache.json', dict(normal_only=True, models=lock,
                  source_lock_sha256=sha256_file(source / 'locked_before_cache.json'),
                  selection_table_sha256=sha256_file(out / 'normal_trials.csv')))

        baseline = read_csv(source / 'comparison.csv')
        size = study['width']
        snapshot_config = yaml.safe_load((ROOT / cfg['configuration_run'] / 'config.yaml').read_text(encoding='utf-8'))
        bound = read_json(ROOT / snapshot_config['prior_run'] / 'verification.json')
        cache = ROOT / cfg['cache']
        cache_binding = read_json(cache / 'inputs.json')
        if sha256_file(base / 'conversion_manifest.json') != cache_binding['conversion_manifest_sha256']:
            raise ValueError('The cache conversion manifest differs')
        for i, (row, cached) in enumerate(zip(records, cache_binding['samples'], strict=True)):
            if (i, row['output'], row['png_sha256'], labels[i]) != (cached['id'], cached['path'], cached['png_sha256'], cached['label']):
                raise ValueError(f'Cache sample identity differs at index {i}')
        cache_ids, conclusions = np.r_[cal, ev], []
        for name in prior_run.MODELS:
            weights, points, transforms, refs, train, test, clean_predictions = stored.pop(name)
            model = MstarClassifier(torch.load(weights, map_location='cpu', weights_only=True)).to(device).eval()
            test_views, predictions = [[v[cache_ids] for v in test]], [clean_predictions[cache_ids]]
            for case in cases:
                path = cache / name / case / 'adv_images.npy'
                if sha256_file(path) != bound['models'][name]['cached_cases'][case]['images_sha256']:
                    raise ValueError(f'Cached images changed for {name}/{case}')
                raw = np.load(path, mmap_mode='r', allow_pickle=False)
                batches = (torch.from_numpy(raw[cache_ids[i:i + cfg['batch_size']]])
                           for i in range(0, len(cache_ids), cfg['batch_size']))
                logits, maps = prior_run.capture(model, points, batches, device)
                test_views.append([transform(x, fn).numpy() for x, fn in zip(maps, transforms, strict=True)])
                predictions.append(logits.argmax(axis=1))
            prediction = np.stack(predictions)
            with np.load(source / f'{name}_evaluation.npz', allow_pickle=False) as prior:
                np.testing.assert_array_equal(prediction, prior['prediction'][:, cache_ids])
                cached_shared = {role: prior[choices[name][str(size)][role]][:, len(dev):]
                                 for role in ('auto', 'auto_single', 'coarse', 'coarse_fixed')}
            del model
            all_views = [np.concatenate(pieces) for pieces in zip(*test_views, strict=True)]
            predicted = prediction.reshape(-1)
            one = {}
            def score_one(d, i):
                key = d, i
                if key not in one:
                    one[key] = class_scores(train, all_views, predicted, refs, d, (i,), cfg)
                return one[key]

            result = {f'baseline_{role}': (choices[name][str(size)][role], 'shared', scores)
                      for role, scores in cached_shared.items()}
            if geometry:
                solved = {}
                with threadpool_limits(limits=2):
                    for rule, (combo, dims) in lock[name]['rules'].items():
                        key = geometry_study.format_key(combo, dims)
                        if key not in solved:
                            raw = geometry_study.score(train, all_views, predicted, refs, combo, dims, cfg,
                                                       prior_run.qp_score, prior_run.CertifiedSimplexQP)
                            solved[key] = raw.reshape(prediction.shape)
                        result[rule] = key, 'shared', solved[key]
                for method, (key, score_rule, value) in result.items():
                    for row in evaluate_scores(value, prediction[:, len(cal):], labels[ev], len(cal), cases, cfg['target_fpr']):
                        conclusions.append(dict(model=name, method=method, key=key, recipe=score_rule, **row))
                np.savez_compressed(out / f'{name}_evaluation.npz', labels=labels[ev], prediction=prediction,
                                    scenes=scenes[ev], **{method: v[2] for method, v in result.items()})
                print(f'{name}: {len(result)} geometry evaluation configurations', flush=True)
                continue
            with threadpool_limits(limits=2):
                for rule, (key, recipe) in lock[name]['rules'].items():
                    combo = unpack(key)
                    width = size // len(combo)
                    matrix = np.stack([score_one(width, i) for i in combo], axis=-1)
                    scales = np.asarray([lock[name]['scales'][f'{width}/B{i+1:02}'] for i in combo]).T
                    score = aggregate(matrix, scales, recipe, study['soft_max_temperature']).reshape(prediction.shape)
                    result[rule] = key, recipe, score
                anchor = next(r['key'] for r in baseline if r['model'] == name and r['width'] == str(size) and r['role'] == 'best_single')
                (block,) = unpack(anchor)
                for dim in (size // 3, size // 2, size):
                    result[f'diagnostic_anchor_{dim}'] = (f'{dim}/B{block+1:02}', 'single',
                                                          score_one(dim, block).reshape(prediction.shape))
                chosen = choices[name][str(size)]['auto']
                combo = unpack(chosen)
                d = size // len(combo)
                same_layers = np.stack([score_one(d, i) for i in combo], axis=-1)
                scales = np.asarray([lock[name]['scales'][f'{d}/B{i+1:02}'] for i in combo]).T
                for recipe in study['fusion_rules']:
                    result[f'diagnostic_same_layers_{recipe}'] = (chosen, recipe,
                        aggregate(same_layers, scales, recipe, study['soft_max_temperature']).reshape(prediction.shape))
                for i in combo:
                    result[f'diagnostic_component_B{i+1:02}'] = (f'{d}/B{i+1:02}', 'single',
                                                               score_one(d, i).reshape(prediction.shape))

            for method, (key, score_rule, value) in result.items():
                for row in evaluate_scores(value, prediction[:, len(cal):], labels[ev], len(cal), cases, cfg['target_fpr']):
                    conclusions.append(dict(model=name, method=method, key=key, recipe=score_rule, **row))
            np.savez_compressed(out / f'{name}_evaluation.npz', labels=labels[ev], prediction=prediction,
                                scenes=scenes[ev], **{method: v[2] for method, v in result.items()})
            print(f'{name}: {len(result)} evaluation configurations', flush=True)
        write_csv(out / 'evaluation.csv', conclusions)
        save_json(out / 'audit.json', dict(lock_sha256=sha256_file(out / 'locked_before_cache.json'),
                                         normal_trials=len(trials), evaluation_rows=len(conclusions),
                                         source_config_sha256=sha256_file(source / 'config.yaml')))
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')


if __name__ == '__main__':
    main()
