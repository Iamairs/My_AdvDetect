"""Apply published clean-label layer criteria and lock their choices before evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'r031_csrd_reference_geometry'))

from select_pairs import create_run, finish_run, load_config, project, read_json, resolve_path, save_json, sha256_file
from score import fit_transform, transform


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_published_clean_selectors.yaml'
METHODS = ('hsv', 'head2toe_group', 'hsv_pca', 'head2toe_feature_penalty')


def hsv_score(x, labels, num_classes, eigen_floor):
    """Xie et al. (3), using the low-rank factor of the between-class covariance."""
    groups = [x[labels == c].astype(float) for c in range(num_classes)]
    if any(not len(group) for group in groups):
        raise ValueError('All classes must be present for HSV')
    centers = np.stack([group.mean(axis=0) for group in groups])
    between = (centers - centers.mean(axis=0)) / np.sqrt(num_classes)
    _, singular, axes = np.linalg.svd(between, full_matrices=False)
    eigen = singular ** 2
    keep = eigen > eigen[0] * eigen_floor
    if not keep.any():
        raise ValueError('The between-class covariance is zero')
    variance = np.mean([np.square((group - center) @ axes[keep].T).mean(axis=0)
                        for group, center in zip(groups, centers, strict=True)], axis=0)
    return float((variance / eigen[keep]).sum() / num_classes)


def normalize_rows(data):
    return data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)


def probe_inputs(features, fit_ids, validation, width, pca_width):
    fitted = [fit_transform(torch.from_numpy(block[fit_ids]), pca_width) for block in features]
    def data(ids):
        return np.concatenate([
            normalize_rows(transform(torch.from_numpy(block[ids]), parameters)[:, :width].numpy().astype(float))
            for block, parameters in zip(features, fitted, strict=True)
        ], axis=1)
    return data(fit_ids), data(validation)


def probe_design(data):
    x = np.column_stack((data, np.ones(len(data))))
    # For softmax cross-entropy the Hessian in logit space is bounded by I/2.
    lipschitz = np.linalg.eigvalsh(x.T @ x)[-1] / (2 * len(x))
    return x, 1 / lipschitz


def probe_fit(x, labels, width, coefficient, step, grouping, options):
    """Minimize mean cross-entropy plus the selected group norm by proximal gradient."""
    n_classes = int(labels.max()) + 1
    target = np.eye(n_classes)[labels]
    weights = np.zeros((x.shape[1], n_classes))
    accelerated = weights.copy()
    momentum = 1.

    rows = np.arange(len(labels))

    def objective(values, *, gradient=False):
        logits = x @ values
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -log_prob[rows, labels].mean()
        if gradient:
            return loss, x.T @ (np.exp(log_prob) - target) / len(labels)
        return loss

    def proximal(values, stride):
        weights = values[:-1].reshape((-1, width if grouping == 'layer' else 1, n_classes))
        norm = np.linalg.norm(weights, axis=(1, 2), keepdims=True)
        weights *= np.maximum(0, 1 - stride * coefficient / np.maximum(norm, 1e-30))
        return values

    stride = step
    for iteration in range(1, options['maximum_steps'] + 1):
        base, grad = objective(accelerated, gradient=True)
        stride = min(stride * 1.1, step * 500)
        while True:
            updated = proximal(accelerated - stride * grad, stride)
            displacement = updated - accelerated
            bound = base + np.sum(grad * displacement) + np.sum(displacement ** 2) / (2 * stride)
            if objective(updated) <= bound + 1e-12:
                break
            stride *= .5
        factor = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
        direction = updated - weights
        if np.sum((accelerated - updated) * direction) > 0:
            accelerated, factor = updated, 1.
        else:
            accelerated = updated + (momentum - 1) / factor * direction
        weights, momentum = updated, factor
        if iteration % 25 == 0 or iteration == options['maximum_steps']:
            _, grad = objective(weights, gradient=True)
            mapped = proximal(weights - step * grad, step)
            residual = np.linalg.norm(weights - mapped) / step
            if residual <= options['gradient_tolerance']:
                break
    if residual > options['gradient_tolerance']:
        raise ValueError(f'Head2Toe probe did not converge ({residual:.3g}, penalty {coefficient:g})')
    logits = x @ weights
    accuracy = float((logits.argmax(1) == labels).mean())
    loss = float(objective(weights))
    scores = np.linalg.norm(weights[:-1].reshape((-1, width, n_classes)), axis=(1, 2))
    return scores, dict(steps=iteration, residual=float(residual), train_accuracy=accuracy, train_cross_entropy=loss)


def chosen(scores, highest=True):
    return np.argsort(-scores if highest else scores, kind='stable')[:2]


def clean_probe_scores(blocks, labels, scenes, width, pca_width, options):
    grid = options['regularizers']
    groups = {'head2toe_group': 'layer', 'head2toe_feature_penalty': 'feature'}
    scores = {method: {penalty: [] for penalty in grid} for method in groups}
    cv = StratifiedGroupKFold(options['probe_folds'], shuffle=True, random_state=options['probe_seed'])
    for fit_ids, check_ids in cv.split(labels, labels, scenes):
        if set(scenes[fit_ids]) & set(scenes[check_ids]):
            raise ValueError('Clean probe validation shares acquisition scenes with fitting')
        train, check = probe_inputs(blocks, fit_ids, check_ids, width, pca_width)
        design, step = probe_design(train)
        for method, grouping in groups.items():
            for penalty in grid:
                relevance, _ = probe_fit(design, labels[fit_ids], width, penalty, step, grouping, options)
                indices = chosen(relevance)[:, None] * width + np.arange(width)[None, :]
                indices = indices.ravel()
                # Refit a classification head on only the retained features, as in Head2Toe.
                readout = LogisticRegression(penalty=None, max_iter=700)
                readout.fit(train[:, indices], labels[fit_ids])
                scores[method][penalty].append(float(readout.score(check[:, indices], labels[check_ids])))
    data, _ = probe_inputs(blocks, np.arange(len(labels)), np.arange(0), width, pca_width)
    design, step = probe_design(data)
    result, detail = {}, {}
    for method, grouping in groups.items():
        penalty = max(grid, key=lambda value: (np.mean(scores[method][value]), value))
        result[method], fit = probe_fit(design, labels, width, penalty, step, grouping, options)
        detail[method] = dict(penalty=penalty, clean_cv=scores[method], **fit)
    return result, detail


def lock_model(run, config, model, provenance):
    prior = resolve_path(config['global_benchmark']['source_run'])
    inputs = read_json(prior / f'{model}_inputs.json')
    original = resolve_path(config['baseline_runs'][model]) / 'split_manifest.json'
    if sha256_file(original) != inputs['split_sha256']:
        raise ValueError('Training split differs from the feature cache')
    rows = read_json(original)['train']
    scenes = np.array([provenance[row['path']] for row in rows])
    width = config['reference_geometry']['budget'] // 2
    pca_width = max(config['selection_rules']['budgets'])
    floor = config['reference_geometry']['eigen_relative_floor']
    names = [name for name in inputs['blocks'] if inputs['widths'][name] >= width]
    with np.load(prior / f'{model}_features.npz', allow_pickle=False) as data:
        labels = data['train_y']
        blocks = [data[f'train__{name}'] for name in names]
    if len(labels) != len(scenes) or len(names) < 2:
        raise ValueError('Invalid clean training inputs')
    raw_hsv = np.array([hsv_score(block, labels, len(inputs['classes']), floor) for block in blocks])
    pca_hsv = np.array([hsv_score(project(block, width, pca_width)[1], labels, len(inputs['classes']), floor)
                        for block in blocks])
    scores, details = clean_probe_scores(blocks, labels, scenes, width, pca_width, config['published_clean_selectors'])
    scores.update(hsv=raw_hsv, hsv_pca=pca_hsv)
    pairs = {method: sorted(names[i] for i in chosen(score, not method.startswith('hsv')))
             for method, score in scores.items()}
    save_json(run / f'{model}_clean_lock.json', dict(model=model, layers=names, pairs=pairs,
              values={key: values.tolist() for key, values in scores.items()}, probe=details,
              normal_count=len(labels), scene_count=len(set(scenes)), training_split_sha256=inputs['split_sha256']))
    print(f'{model}: {pairs}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    run = create_run(config, 'mstar-csrd-published-clean-selectors')
    print(f'RUN_DIR={run}', flush=True)
    dataset = resolve_path(config['dataset_root'])
    manifest = read_json(dataset / 'conversion_manifest.json')
    provenance = {row['output']: row['parent_scene'] for row in manifest['records']}
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            for model in config['baseline_runs']:
                lock_model(run, config, model, provenance)
    except Exception as error:
        finish_run(run, 'failed', error=str(error))
        raise
    hashes = {model: sha256_file(run / f'{model}_clean_lock.json') for model in config['baseline_runs']}
    finish_run(run, 'selection_complete', clean_lock_sha256=hashes)


if __name__ == '__main__':
    main()
