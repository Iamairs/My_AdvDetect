"""Measure CSRD's response to broken alignment of normal feature identities."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score

from diagnose import empirical_rate


def pair_groups(features, labels, scenes, predicted, folds, width, seed):
    """Permute only correctly classified images within a class and across scenes."""
    match = np.concatenate([layer[:, :width] / np.sqrt(min(layer.shape[1], width)) for layer in features], axis=1)
    generator = np.random.default_rng(seed)
    output, audit = [], []
    for fit, check in folds:
        pairs = {'near': [], 'random': []}
        distinct = 0
        for label in np.unique(labels[check]):
            eligible = check[(labels[check] == label) & (predicted[check] == label)]
            if len(eligible) < 2:
                continue
            allowed = scenes[eligible, None] != scenes[eligible]
            distances = cdist(match[eligible], match[eligible], metric='sqeuclidean')
            random = generator.random(allowed.shape)
            chosen = {}
            for name, cost in (('near', distances), ('random', random)):
                try:
                    src, dst = linear_sum_assignment(np.where(allowed, cost, np.inf))
                except ValueError:
                    break
                chosen[name] = np.stack([eligible[src], eligible[dst]], axis=1)
            if len(chosen) != 2:
                continue
            distinct += 1
            for name, edges in chosen.items():
                pairs[name].append(edges)
        if not distinct:
            raise ValueError('This fold has no same-class permutation across disjoint scenes')
        pairs = {name: np.concatenate(result, axis=0) for name, result in pairs.items()}
        left, right = pairs['near'].T
        far_left, far_right = pairs['random'].T
        np.testing.assert_array_equal(left, far_left)
        for origin, destination in ((left, right), (far_left, far_right)):
            np.testing.assert_array_equal(np.sort(origin), np.sort(destination))
            np.testing.assert_array_equal(labels[origin], labels[destination])
            if np.any(scenes[origin] == scenes[destination]):
                raise ValueError('A donor belongs to the original scene')
        audit.append(dict(rows=int(len(left)), classes=distinct,
                          near_distance=float(np.mean(np.linalg.norm(match[left] - match[right], axis=1))),
                          random_distance=float(np.mean(np.linalg.norm(match[far_left] - match[far_right], axis=1)))))
        output.append((fit, left, {'near': right, 'random': far_right}))
    return output, audit


def evaluate(train, views, refs, combo, dims, labels, base, pairs, cfg, score, qp, solver):
    res = {}
    for donor_rule in ('near', 'random'):
        fold_gain, fold_tpr, fold_auc, fold_increase = [], [], [], []
        for fit, receiver, donors in pairs:
            cut = empirical_rate(base[fit], cfg['target_fpr'])
            original = base[receiver]
            alternative = []
            destination = donors[donor_rule]
            for replaced in combo:
                parts = {i: views[i][destination if i == replaced else receiver] for i in combo}
                value = score(train, parts, labels[receiver], refs, combo, dims, cfg, qp, solver)
                alternative.append(value)
            values = np.stack(alternative)
            fold_tpr.append(float((values > cut).mean()))
            fold_gain.append(float((values > cut).mean() - (original > cut).mean()))
            fold_increase.append(float(np.mean(values - original)))
            outcome = np.r_[np.zeros(len(receiver)), np.ones(values.size)]
            fold_auc.append(float(roc_auc_score(outcome, np.r_[original, values.ravel()])))
            # Replacing the sole layer is a class-preserving permutation of scores.
            if len(combo) == 1:
                np.testing.assert_allclose(np.sort(values[0]), np.sort(original), atol=2e-6, rtol=2e-6)
        res.update({f'{donor_rule}_{key}': float(np.mean(value)) for key, value in
                    dict(tpr=fold_tpr, gain=fold_gain, auc=fold_auc, mean_increase=fold_increase).items()})
    return res
