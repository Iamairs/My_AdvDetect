from __future__ import annotations

import numpy as np
import osqp
from scipy import sparse
import torch

from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform


def circular_distance(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


class OfflineSimplex:
    """Float64 offline scoring for changing reference sets, with certified objective gaps."""

    def __init__(self, config):
        self.config = config
        self.states = {}
        self.worst_gap = 0.0
        self.solved = 0

    def state(self, k):
        if k not in self.states:
            column, row = np.tril_indices(k)
            p = sparse.csc_matrix((np.where(row == column, 2.0, 0.0), (row, column)), shape=(k, k))
            solver = osqp.OSQP()
            solver.setup(P=p, q=np.zeros(k), A=sparse.vstack([sparse.eye(k), np.ones((1, k))], format='csc'),
                         l=np.r_[np.zeros(k), 1.0], u=np.r_[np.full(k, np.inf), 1.0],
                         verbose=False, eps_abs=self.config['eps'], eps_rel=self.config['eps'],
                         max_iter=self.config['max_iter'], polishing=True, warm_starting=True)
            self.states[k] = solver, row, column, np.full(k, 1 / k), np.zeros(k + 1)
        return self.states[k]

    def score(self, banks, query, eta):
        layers, k, width = banks.shape
        scale = layers * width
        refs = banks.transpose(1, 0, 2).reshape(k, -1)
        target = query.reshape(-1)
        gram = refs @ refs.T / scale + eta * np.eye(k)
        linear = refs @ target / scale
        solver, row, col, start, zero = self.state(k)
        solver.update(Px=2 * gram[row, col], q=-2 * linear)
        solver.warm_start(x=start, y=zero)
        result = solver.solve(raise_error=True)
        if result.info.status_val != 1 or not np.isfinite(result.x).all():
            raise RuntimeError(f'OSQP did not converge: {result.info.status}')
        w = np.maximum(result.x, 0)
        w /= w.sum()
        grad = 2 * (gram @ w - linear)
        gap = float(grad @ w - grad.min())
        if gap > self.config['max_gap']:
            raise RuntimeError(f'QP Frank–Wolfe gap {gap:.3g} exceeds the frozen limit')
        self.worst_gap = max(self.worst_gap, gap)
        self.solved += 1
        layer_residuals = np.square(banks.transpose(0, 2, 1) @ w - query).mean(axis=1)
        return float(layer_residuals.mean() + eta * (w @ w)), layer_residuals


class ReferenceStudy:
    def __init__(self, fit_features, labels, angles, scenes, cfg):
        self.cfg = cfg
        self.transforms = [fit_transform(x, cfg['pca_dim']) for x in fit_features]
        self.fit = self.embed(fit_features)
        self.angles = angles
        self.scenes = scenes
        self.solver = OfflineSimplex(cfg['solver'])
        self.by_class = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
        self.angle_null = np.tile(angles, (cfg['angle_null_repeats'], 1))
        self.fixed = {}
        for c, ids in self.by_class.items():
            joined = torch.from_numpy(self.fit[ids].reshape(len(ids), -1))
            for name, k in [('A_global64', cfg['baseline_k']), ('B_global16', cfg['matched_k'])]:
                selected = ids[choose_medoids(joined, k, cfg['seed'] + c).numpy()]
                self.fixed[name, c] = np.r_[selected, ids[~np.isin(ids, selected)]]
            for repeat, shuffled in enumerate(self.angle_null):
                rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], 1, repeat, c]))
                shuffled[ids] = rng.permutation(angles[ids])
        k = cfg['matched_k']
        self.identity_permutations = []
        for repeat in range(cfg['identity_null_repeats']):
            rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], 2, repeat]))
            self.identity_permutations.append(np.stack([np.arange(k)] + [rng.permutation(k) for _ in self.transforms[1:]]))

    def embed(self, features):
        return np.stack([transform(x, t).numpy() for x, t in zip(features, self.transforms)], axis=1).astype(np.float64)

    def shared(self, ids, query):
        return self.solver.score(self.fit[ids].transpose(1, 0, 2), query, self.cfg['eta'])[0]

    def score(self, query, pred, angle, scene, angular_error, diagnose_far=False):
        cfg = self.cfg
        k = cfg['matched_k']
        pool = self.by_class[pred]
        pool = pool[self.scenes[pool] != scene]
        if len(pool) < cfg['baseline_k']:
            raise ValueError('Insufficient reference coverage after scene exclusion')

        def near(angles, azimuth):
            return pool[np.argsort(circular_distance(angles[pool], azimuth), kind='stable')[:k]]

        selection = {name: self.fixed[name, pred][self.scenes[self.fixed[name, pred]] != scene][:count]
                     for name, count in [('A_global64', cfg['baseline_k']), ('B_global16', k)]}
        selection['C_angle16'] = near(self.angles, angle)
        selection['E_feature16'] = pool[np.argsort(np.square(self.fit[pool] - query).mean(axis=(1, 2)), kind='stable')[:k]]
        for repeat, fake_angles in enumerate(self.angle_null):
            selection[f'D_shuffle{repeat:02d}'] = near(fake_angles, angle)
        for std in cfg['angle_error_std_degrees']:
            selection[f'C_error{std}'] = near(self.angles, angle + std * angular_error)
        if diagnose_far:
            selection['diagnostic_far90'] = near(self.angles, angle + 90)
        scores = {name: self.shared(ids, query) for name, ids in selection.items()}
        ids = selection['C_angle16']
        banks = self.fit[ids].transpose(1, 0, 2)
        independent = [self.solver.score(d[None], x[None], cfg['eta'])[0] for d, x in zip(banks, query)]
        scores['C_independent'] = float(np.mean(independent))
        scores['C_last_layer'] = independent[-1]
        if scores['C_angle16'] < scores['C_independent'] - 2 * cfg['solver']['max_gap']:
            raise RuntimeError('Shared score violates the independent lower bound')
        for repeat, permutation in enumerate(self.identity_permutations):
            shuffled = banks[np.arange(len(banks))[:, None], permutation]
            scores[f'C_identity{repeat:02d}'] = self.solver.score(shuffled, query, cfg['eta'])[0]
        return scores, selection
