"""Compare deleting linearly azimuth-related directions with deleting random directions."""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from threadpoolctl import threadpool_limits
import torch

from extract import load_config, read_json, resolve_path
from compare import Bank, fit_scores, fit_transform, prior_run, transform, write_csv
from complement import alarm_at, paired_counts
from probe import angle_error, circle, fit_targets
from sensitive_layers_report import intervals


def orthogonal_complement(matrix):
    q, _ = np.linalg.qr(matrix, mode='complete')
    return q[:, matrix.shape[1]:].astype(np.float32)


def aspect_space(x, labels, angles, alpha):
    centered, target = x.copy(), circle(angles)
    for cls in np.unique(labels):
        selected = labels == cls
        centered[selected] -= centered[selected].mean(0)
        target[selected] -= target[selected].mean(0)
    return Ridge(alpha=alpha, fit_intercept=False).fit(centered, target).coef_.T


def study_model(run, name, config, metadata):
    layers = read_json(run / f'{name}_layers.json')
    info, solver = config['information'], config['detector']
    roles = ('calibration', 'test', *layers['conditions'])
    anchors = layers['anchors']
    train_pose = np.array([r['angle'] for r in metadata['train']])
    test_pose = np.array([r['angle'] for r in metadata['test']])
    scenes = np.array([r['scene'] for r in metadata['test']])
    width = info['controlled_budget'] // 3
    measured, comparisons, details = [], [], {}
    with np.load(run / f'{name}_features.npz', allow_pickle=False) as features:
        train_y, test_y = features['train_labels'], features['test_labels']
        references = features['references']
        checkpoint_pred = [features[f'{r}_pred'] for r in roles]
        eligible = np.stack([(checkpoint_pred[1] == test_y) & (p != test_y) for p in checkpoint_pred[2:]])
        predictions = np.concatenate(checkpoint_pred)
        cuts = np.cumsum([len(p) for p in checkpoint_pred])[:-1]

        def fit_tap(kind, tap, dimension):
            def get(role):
                return torch.from_numpy(features[f'{role}__{kind}__{tap}'])
            fit = fit_transform(get('train'), dimension)
            return transform(get('train'), fit).numpy(), [transform(get(r), fit).numpy() for r in roles]

        early, in_roles = fit_tap('grid', anchors['early'], width + 2)
        middle, last = (fit_tap('gap', anchors[key], width) for key in ('middle', 'late'))
        auxiliary = {
            key: (fit[references], np.concatenate(applied))
            for key, (fit, applied) in [('middle', middle), ('late', last)]
        }
        directions = aspect_space(early, train_y, train_pose, info['ridge_alpha'])
        if np.linalg.matrix_rank(directions) != 2:
            raise ValueError('Expected two independent orientation directions')
        projections = {'without_pose': orthogonal_complement(directions)}
        for salt in (1, 2, 3):
            rng = np.random.default_rng(info['seed'] + salt)
            projections[f'without_random_{salt}'] = orthogonal_complement(rng.normal(size=directions.shape))
        variants = {}
        for key, projection in projections.items():
            train = early @ projection
            test = in_roles[1] @ projection
            label, pose, xy, _ = fit_targets(train, test, train_y, test_y, train_pose,
                                             features['train_centroid'], info['ridge_alpha'], info['seed'])
            aspect_mae = angle_error(pose[:, :2], test_pose).mean()
            bank = np.concatenate([train[references], *[v[0] for v in auxiliary.values()]], axis=-1)
            query = np.concatenate([np.concatenate(in_roles) @ projection,
                                    *[v[1] for v in auxiliary.values()]], axis=-1)
            fitted = Bank.fit(bank, solver['eta'], solver['gap_limit'], prior_run.CertifiedSimplexQP)
            values, _ = fit_scores(fitted, query, predictions, width, config['solver_batch_size'], rescore=False)
            _, clean, *positive = np.split(values['value'], cuts)
            marks = np.stack([scores >= alarm_at(clean, scores[eligible[i]], solver['target_fpr'])
                              for i, scores in enumerate(positive)])
            variants[key] = marks
            measured.append(dict(model=name, method=key, angle_mae=aspect_mae,
                                 class_balanced=balanced_accuracy_score(test_y, label),
                                 centroid_r2=r2_score(features['test_centroid'], xy),
                                 aligned_tpr=np.mean((marks & eligible).sum(1) / eligible.sum(1))))
            details[f'{key}_scores'] = np.stack([clean, *positive])
            details[f'{key}_alarm'] = marks
        treatment = variants['without_pose']
        differences = []
        for key, control in variants.items():
            if key == 'without_pose':
                continue
            rescued, lost = paired_counts(control, treatment, eligible)
            differences.append(rescued.astype(float) - lost)
            comparisons.append(dict(model=name, reference=key, rescued=int(rescued.sum()), lost=int(lost.sum()),
                                    effect=np.mean(differences[-1].sum(1) / eligible.sum(1)), lo='', hi=''))
        average = np.mean(differences, axis=0)
        lo, hi = intervals(average, eligible, scenes, info['bootstrap_repeats'], info['seed'])
        comparisons.append(dict(model=name, reference='mean_of_three', rescued='', lost='',
                                effect=np.mean(average.sum(1) / eligible.sum(1)), lo=lo, hi=hi))
        details['eligible'] = eligible
    np.savez_compressed(run / f'{name}_pose_ablation.npz', **details)
    return measured, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    identities = read_json(run / 'identities.json')
    main_rows, effect_rows = [], []
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for name in config['run_models']:
            rows, effects = study_model(run, name, config, identities)
            main_rows.extend(rows)
            effect_rows.extend(effects)
            write_csv(run / 'pose_ablation_metrics.csv', main_rows)
            write_csv(run / 'pose_ablation_deltas.csv', effect_rows)
            print(f'{name}: assessed angle readout and four rank-matched detector variants', flush=True)


if __name__ == '__main__':
    main()
