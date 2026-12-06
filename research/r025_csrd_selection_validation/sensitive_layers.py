"""CSRD layer selection with held-out scenes and cached perturbations."""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from metric_ablation import (CONDITIONS, Bank, calibrate_threshold, create_run, finish_run, fit_scores,
                             load_config, model_inputs, prior_run, resolve_path, save_json, write_csv)


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_sensitive_layers.yaml'
VARIANTS = ('fixed', 'largest_change', 'benign_adjusted', 'development_detector',
            'stable_equal', 'stable_weighted', 'inconsistency', 'joint_and_inconsistency')


def benign_views(cfg):
    def contrast(x):
        mean = x.mean((2, 3), keepdim=True)
        return (mean + cfg['low_contrast'] * (x - mean)).clamp(0, 1)

    def translate(x):
        return F.pad(x, (cfg['shift_pixels'], 0, 0, 0), mode='reflect')[..., :x.shape[-1]]

    return {'dark': lambda x: x * cfg['dark'], 'bright': lambda x: (x * cfg['bright']).clamp(0, 1),
            'low_contrast': contrast, 'shift': translate}


def rate_cut(scores, alpha=.05):
    return np.sort(scores)[len(scores) - 1 - int(alpha * len(scores))]


def coordinates(x, center):
    median, high = np.quantile(center, [.5, .95])
    return (x - median) / max(float(high - median), 1e-10)


def layer_choices(blocks, singles, bank, labels, predictions, dev, source, benign, config):
    clean_good = dev[predictions[1][dev] == labels[dev]]
    evidence = []
    for layer, views in blocks.items():
        normal = views[1]

        def distance(view, ids):
            return np.mean((views[view][ids] - normal[ids]) ** 2, axis=1) ** .5

        hits = {c: clean_good[predictions[c][clean_good] != labels[clean_good]] for c in source}
        if any(len(ids) == 0 for ids in hits.values()):
            raise ValueError('No successful sample for layer selection')
        raw = float(np.mean([np.median(distance(c, ids)) for c, ids in hits.items()]))
        benign_cut = max(np.quantile(distance(c, clean_good), .95) for c in benign)
        q = rate_cut(singles[layer][1][clean_good])
        detect = float(np.mean([(singles[layer][c][ids] > q).mean() for c, ids in hits.items()]))
        false_alarms = float(max((singles[layer][c][dev] > q).mean() for c in benign))
        centroid = bank[layer].mean(axis=1)
        nearest = ((normal[clean_good, None] - centroid[None]) ** 2).mean(axis=2).argmin(axis=1)
        agreement = float((nearest == labels[clean_good]).mean())
        evidence.append(dict(layer=layer, paired_shift=raw, benign_q95=float(benign_cut),
                             ratio=raw / max(float(benign_cut), 1e-10), dev_detection=detect,
                             benign_alarm=false_alarms, centroid_agreement=agreement))
    picked = {}
    for rule, field in [('largest_change', 'paired_shift'), ('benign_adjusted', 'ratio'),
                        ('development_detector', 'dev_detection')]:
        ranked = sorted(evidence, key=lambda row: (-row[field], row['layer']))
        picked[rule] = [row['layer'] for row in ranked[:3]]
    responsive = picked['benign_adjusted'][:2]
    allowed = [r for r in evidence if r['layer'] not in responsive]
    cutoff = config['anchor_min_class_agreement'] * max(r['centroid_agreement'] for r in allowed)
    anchor = min((r for r in allowed if r['centroid_agreement'] >= cutoff),
                 key=lambda r: (r['benign_alarm'], r['benign_q95'], r['layer']))['layer']
    picked['stable_equal'] = [anchor, *responsive]
    return picked, evidence


def measure(normal, altered, benign, calibration, correct, success):
    control = normal[correct]
    positive = altered[success]
    auc = roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(altered))], np.r_[normal, altered])
    auc_success = roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(positive))], np.r_[normal, positive])
    truth = np.r_[np.zeros(len(control)), np.ones(len(positive))]
    fpr, tpr, _ = roc_curve(truth, np.r_[control, positive], drop_intermediate=False)
    cutoff = rate_cut(control)
    hit = (altered > cutoff) & success
    np.testing.assert_allclose(tpr[fpr <= .05].max(), hit.sum() / success.sum())
    tau = calibrate_threshold(calibration, .05)['threshold']
    values = dict(n_clean=len(normal), n_success=len(positive), auroc=float(auc), auroc_success=float(auc_success),
                  tpr1=float(tpr[fpr <= .01].max()), tpr5=float(hit.sum() / success.sum()), tpr10=float(tpr[fpr <= .10].max()),
                  frozen_tpr=float((positive > tau).mean()), frozen_fpr=float((normal > tau).mean()),
                  cutoff=float(cutoff), tau=float(tau))
    for name, view in benign.items():
        values[f'fpr_{name}'] = float((view > tau).mean())
    return values, hit


def run_model(model, previous, config, output):
    transformations = benign_views(config['benign'])
    order, points, train, ids, query, _, classes, labels, scenes, replay = model_inputs(
        model, previous, config, output, all_candidates=True, benign_views=transformations)
    dimension = config['fixed_dimensions_per_layer']
    if len(order['fixed']) != 3 or len(points) < 4 or any(v.shape[1] != dimension for v in train.values()):
        raise ValueError('Expected at least four candidate positions and equal per-layer width')
    source_positions = {'pgd': (2, 3), 'autoattack': (4, 5)}
    benign_positions = dict(zip(transformations, range(6, 6 + len(transformations)), strict=True))
    slices = np.cumsum([len(p) for p in classes[:-1]])
    blocks = {i: np.split(coords, slices) for i, coords in query.items()}
    bank = {i: v[ids] for i, v in train.items()}
    predictions = np.concatenate(classes)
    eta, tolerance = (config['detector'][key] for key in ('eta', 'gap_limit'))

    @lru_cache(maxsize=None)
    def joint(layers, weights):
        scales = np.sqrt(len(layers) * np.array(weights))
        pairs = list(zip(layers, scales, strict=True))
        references = np.concatenate([bank[i] * scale for i, scale in pairs], axis=-1)
        queries = np.concatenate([query[i] * scale for i, scale in pairs], axis=-1)
        fitted = Bank.fit(references, eta, tolerance, prior_run.CertifiedSimplexQP)
        scores, _ = fit_scores(fitted, queries, predictions, dimension, config['solver_batch_size'], rescore=False)
        return np.split(scores['value'], slices)

    singles = {i: joint((i,), (1.,)) for i in bank}
    equal = (1 / 3,) * 3
    w = config['anchor_weight']
    stronger = (w, (1 - w) / 2, (1 - w) / 2)
    splitter = StratifiedGroupKFold(config['folds'], shuffle=True, random_state=config['development_seed'])
    clean_correct = classes[1] == labels
    results, choices, scored = [], [], {}
    scenes = np.asarray(scenes)
    for fold, (dev, test) in enumerate(splitter.split(labels, labels, groups=scenes)):
        assert not set(scenes[dev]) & set(scenes[test])
        for family, source in source_positions.items():
            target = [i for i in range(2, 6) if i not in source]
            picked, evidence = layer_choices(blocks, singles, bank, labels, classes, dev, source,
                                            benign_positions.values(), config)
            picked['fixed'] = order['fixed']
            scores = {rule: joint(tuple(layers), equal) for rule, layers in picked.items()}
            anchor, first, second = picked['stable_equal']
            soft = joint((anchor, first, second), stronger)
            partner = joint((first, second), (.5, .5))
            gap = [s - w * a - (1 - w) * b for s, a, b in zip(soft, singles[anchor], partner, strict=True)]
            if min(np.min(value) for value in gap) < -5 * tolerance:
                raise ValueError('Common fit is below its independently optimized lower bound')
            gap = [np.maximum(value, 0) for value in gap]
            scores['stable_weighted'] = soft
            scores['inconsistency'] = gap
            scores['joint_and_inconsistency'] = [np.maximum(coordinates(x, soft[1][dev]), coordinates(g, gap[1][dev]))
                                                 for x, g in zip(soft, gap, strict=True)]
            choices.append(dict(fold=fold, development_family=family, dev_ids=dev.tolist(), test_ids=test.tolist(),
                                layouts={key: [points[i].path for i in layers] for key, layers in picked.items()},
                                layer_evidence=[dict(row, path=points[row['layer']].path) for row in evidence]))
            for view in target:
                success = clean_correct[test] & (classes[view][test] != labels[test])
                prefix = f'{fold}_{family}_{view}'
                for name in VARIANTS:
                    values = scores[name]
                    benign = {k: values[i][test] for k, i in benign_positions.items()}
                    row, hits = measure(values[1][test], values[view][test], benign, values[0], clean_correct[test], success)
                    results.append(dict(model=model, fold=fold, development_family=family, condition=CONDITIONS[view - 2],
                                        method=name, **row))
                    key = f'{prefix}_{name}'
                    scored[key] = np.vstack([values[1][test], values[view][test], *benign.values(), hits])
                    scored[f'{key}_cal'] = values[0]
                scored[f'{prefix}_correct'] = clean_correct[test]
                scored[f'{prefix}_success'] = success
    save_json(output / f'{model}_choices.json', dict(choices=choices, replay=replay))
    np.savez_compressed(output / f'{model}_scores.npz', scenes=scenes, **scored)
    print(f'{model}: verified ROC for {len(results)} rows', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    output = create_run(config, 'mstar-csrd-sensitive-layers')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(2)
    results = []
    try:
        with threadpool_limits(limits=2):
            for model, path in config['baseline_runs'].items():
                results.extend(run_model(model, resolve_path(path), config, output))
                write_csv(output / 'metrics.csv', results)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', models=list(config['baseline_runs']))


if __name__ == '__main__':
    main()
