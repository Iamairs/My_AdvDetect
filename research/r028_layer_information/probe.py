"""Read class, circular aspect and brightness centroid from frozen representations."""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

from extract import load_config, read_json, resolve_path
from compare import fit_transform, transform, write_csv


def circle(angle, harmonic=1):
    phase = np.deg2rad(angle * harmonic)
    return np.column_stack((np.cos(phase), np.sin(phase)))


def angle_error(estimate, truth, harmonic=1):
    predicted = np.rad2deg(np.arctan2(estimate[:, 1], estimate[:, 0])) / harmonic
    period = 360. / harmonic
    return np.abs((predicted - truth + period / 2.) % period - period / 2.)


def shuffled_grid(x, seed, grid):
    """Scramble grid position per chip, with one shared order for all channels."""
    rng = np.random.default_rng(seed)
    cells = grid ** 2
    positions = np.argsort(rng.random((len(x), cells)), axis=1)
    return np.take_along_axis(x.reshape(len(x), -1, cells), positions[:, None, :], axis=2).reshape(x.shape)


def representations(x, y, width):
    if width is None:
        mean = x.mean(0)
        scale = np.maximum(x.std(0), 1e-5)
        return (x - mean) / scale, (y - mean) / scale
    if width > min(x.shape):
        raise ValueError('Probe requires more coordinates than a tap can provide')
    plan = fit_transform(torch.from_numpy(x), width)
    return (transform(torch.from_numpy(value), plan).numpy() for value in (x, y))


def predict_aspect(train, test, labels, test_labels, angles, alpha, permutation=None):
    y = np.column_stack((circle(angles), circle(angles, 2)))
    output = np.full((len(test), 4), np.nan)
    for label in np.unique(test_labels):
        left, right = np.flatnonzero(labels == label), test_labels == label
        if not len(left):
            raise ValueError('A held-out class has no same-class probe training samples')
        target = y[left] if permutation is None else y[permutation.permutation(left)]
        output[right] = Ridge(alpha=alpha, solver='cholesky').fit(train[left], target).predict(test[right])
    return output


def predict_controls(angles, labels, test_labels):
    return np.vstack([circle(angles[labels == label]).mean(0) for label in test_labels])


def fit_targets(x, test, classes, true_classes, angles, centroid, alpha, shuffle_seed):
    target = np.eye(int(classes.max()) + 1)[classes]
    label = Ridge(alpha=alpha, solver='cholesky').fit(x, target).predict(test).argmax(1)
    pose = predict_aspect(x, test, classes, true_classes, angles, alpha)
    XY = Ridge(alpha=alpha, solver='cholesky').fit(x, centroid).predict(test)
    control = predict_aspect(x, test, classes, true_classes, angles, alpha,
                             np.random.default_rng(shuffle_seed))
    return label, pose, XY, control


def prediction_sets(x, y, width, train_y, test_y, train_a, test_a, train_c, test_c, folds, options):
    alpha, seed = options['ridge_alpha'], options['seed']
    train, test = representations(x, y, width)
    yield '17_to_15', fit_targets(train, test, train_y, test_y, train_a, train_c, alpha, seed)
    if folds is not None:
        inside = [np.empty((len(y), *shape), dtype=dtype)
                  for shape, dtype in (((), int), ((4,), float), ((2,), float), ((4,), float))]
        for fold, (a, b) in enumerate(folds):
            fit, held = representations(y[a], y[b], width)
            outcomes = fit_targets(fit, held, test_y[a], test_y[b], test_a[a], test_c[a], alpha, seed + fold)
            for item, values in zip(inside, outcomes, strict=True):
                item[b] = values
        yield '15_scene_cv', inside


def verify_splits(test_y, scenes, options):
    cv = StratifiedGroupKFold(options['within_test_folds'], shuffle=True, random_state=options['seed'])
    folds = list(cv.split(test_y, test_y, scenes))
    for a, b in folds:
        if (set(scenes[a]) & set(scenes[b]) or set(test_y[a]) != set(test_y) or set(test_y[b]) != set(test_y)):
            raise ValueError('Pose CV folds have scene overlap or a missing class')
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in folds])), np.arange(len(test_y)))
    return folds


def scores(model, layers, ids, arrays, options):
    train_y, test_y = arrays['train_labels'], arrays['test_labels']
    train_a, test_a = (np.array([r['angle'] for r in ids[key]]) for key in ('train', 'test'))
    scenes = np.array([r['scene'] for r in ids['test']])
    train_c, test_c = arrays['train_centroid'], arrays['test_centroid']
    seen = {(r['label'], r['serial']) for r in ids['train']}
    unseen = np.array([(r['label'], r['serial']) not in seen for r in ids['test']])
    folds = verify_splits(test_y, scenes, options)
    prior = {'17_to_15': angle_error(predict_controls(train_a, train_y, test_y), test_a)}
    prior['15_scene_cv'] = np.empty(len(test_y))
    for a, b in folds:
        prior['15_scene_cv'][b] = angle_error(predict_controls(test_a[a], test_y[a], test_y[b]), test_a[b])
    metrics, per_class, predictions = [], [], {'prior17': prior['17_to_15'], 'prior15': prior['15_scene_cv']}
    for position, tap in enumerate(layers['blocks'], start=1):
        anchor = next((key for key, point in layers['anchors'].items() if tap == point), '')
        reps = [('gap', 'gap_native', None), ('gap', 'gap_pca32', options['probe_width'])]
        if anchor:
            reps.extend([('map', 'map_pca32', options['probe_width']), ('grid', 'grid_pca32', options['probe_width']),
                         ('grid', 'grid_shuffled_pca32', options['probe_width'])])
            if f'train__cls__{tap}' in arrays:
                reps.append(('cls', 'cls_pca32', options['probe_width']))
        for kind, rep, width in reps:
            x, y = arrays[f'train__{kind}__{tap}'], arrays[f'test__{kind}__{tap}']
            if rep == 'grid_shuffled_pca32':
                x = shuffled_grid(x, options['seed'] + 1, options['spatial_grid'])
                y = shuffled_grid(y, options['seed'] + 2, options['spatial_grid'])
            for protocol, (classification, pose, centroid, control) in prediction_sets(
                x, y, width, train_y, test_y, train_a, test_a, train_c, test_c, folds if anchor else None, options,
            ):
                error = angle_error(pose[:, :2], test_a)
                ax_error = angle_error(pose[:, 2:], test_a, 2)
                shuffled_error = angle_error(control[:, :2], test_a)
                shared = dict(model=model, position=position, layer=tap, anchor=anchor,
                              representation=rep, protocol=protocol, dimension=width or x.shape[1])
                per_label = []
                for name in np.unique(test_y):
                    use = test_y == name
                    row = dict(**shared, label=int(name), n_test=int(use.sum()), angle_mae=error[use].mean(),
                               angle_prior_mae=prior[protocol][use].mean(), angle_within_30=(error[use] <= 30).mean())
                    per_class.append(row)
                    per_label.append(row)
                metrics.append(dict(
                    **shared, n_test=len(test_y), class_acc=np.mean(classification == test_y),
                    class_balanced=balanced_accuracy_score(test_y, classification),
                    angle_mae=np.mean(error), angle_macro_mae=np.mean([r['angle_mae'] for r in per_label]),
                    angle_prior_mae=prior[protocol].mean(), angle_shuffled_mae=shuffled_error.mean(),
                    angle_axial_mae=ax_error.mean(), angle_within_30=(error <= 30).mean(),
                    angle_unseen_serial_mae=error[unseen].mean() if unseen.any() and protocol == '17_to_15' else '',
                    n_unseen_serial=int(unseen.sum()) if protocol == '17_to_15' else '',
                    centroid_r2=r2_score(test_c, centroid),
                ))
                if anchor:
                    predictions[f'{anchor}__{rep}__{protocol}__angle_error'] = error
                    predictions[f'{anchor}__{rep}__{protocol}__classification'] = classification
    return metrics, per_class, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    headers = read_json(run / 'identities.json')
    options = config['information']
    torch.set_num_threads(2)
    metrics, by_class = [], []
    with threadpool_limits(limits=2):
        for model in config['run_models']:
            layers = read_json(run / f'{model}_layers.json')
            with np.load(run / f'{model}_features.npz', allow_pickle=False) as raw:
                values, groups, arrays = scores(model, layers, headers, raw, options)
            metrics.extend(values)
            by_class.extend(groups)
            np.savez_compressed(run / f'{model}_probe_predictions.npz', **arrays)
            write_csv(run / 'probe_metrics.csv', metrics)
            write_csv(run / 'probe_per_class.csv', by_class)
            print(f'{model}: measured {len(values)} feature / protocol combinations', flush=True)


if __name__ == '__main__':
    main()
