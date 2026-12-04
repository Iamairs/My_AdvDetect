"""Find feature regimes from normal-image similarities, then search within them."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from diagnose import empirical_rate
import identity


def alignment(layers, labels=None):
    centered = []
    for item in layers:
        x = np.array(item, dtype=np.float64, copy=True)
        if labels is None:
            x -= x.mean(axis=0)
        else:
            for label in np.unique(labels):
                keep = labels == label
                x[keep] -= x[keep].mean(axis=0)
        centered.append(x)
    norms = [np.linalg.norm(x.T @ x) for x in centered]
    if min(norms) == 0:
        raise ValueError('CKA is undefined for a constant representation')
    return np.asarray([[np.linalg.norm(x.T @ y) ** 2 / (a * b)
                        for y, b in zip(centered, norms, strict=True)]
                       for x, a in zip(centered, norms, strict=True)]).clip(0, 1)


def segment(similarity, n):
    size = len(similarity)
    if not 1 <= n <= size:
        raise ValueError('The number of feature regimes must fit the discovered blocks')
    distance = 1 - similarity
    segments = {}
    for start in range(size):
        for end in range(start + 1, size + 1):
            within = distance[start:end, start:end].sum(axis=0)
            medoid = int(np.argmin(within))
            segments[start, end] = float(within[medoid]), start + medoid

    @lru_cache(maxsize=None)
    def best(end, count):
        if count == 1:
            cost, representative = segments[0, end]
            return cost, (representative,), ()
        possibilities = []
        for start in range(count - 1, end):
            cost, representatives, boundaries = best(start, count - 1)
            extra, representative = segments[start, end]
            possibilities.append((cost + extra, (*representatives, representative), (*boundaries, start)))
        return min(possibilities)

    _, medoids, boundaries = best(size, n)
    return medoids, boundaries


def pack(data, combo, dimensions):
    size = sum(dimensions)
    return np.concatenate([data[i][..., :d] * np.sqrt(size / (len(combo) * d))
                           for i, d in zip(combo, dimensions, strict=True)], axis=-1)


def score(train, query, labels, refs, combo, dimensions, cfg, qp, solver):
    bank = pack([v[refs] for v in train], combo, dimensions)
    q = pack(query, combo, dimensions)
    if labels is None:
        n = len(refs)
        values, _ = qp(bank, np.repeat(q, n, axis=0), np.tile(np.arange(n), len(q)), cfg, solver)
        return values.reshape(len(q), n)
    values, _ = qp(bank, q, labels, cfg, solver)
    return values


def format_key(combo, dims):
    return f"{sum(dims)}/" + '+'.join(f'B{i + 1:02}:{d}' for i, d in zip(combo, dims, strict=True))


def select(raw, train_y, train, normal, refs, logits, labels, scenes, cfg, study, geometry, qp, solver):
    width = study['width']
    group_count = min(geometry['candidate_count'], len(raw))
    active_pools = geometry.get('active_pools')
    matrices = {'global': alignment(raw)}
    if not active_pools or 'within_class' in active_pools:
        matrices['within_class'] = alignment(raw, train_y)
    groups = {name: segment(matrix, group_count) for name, matrix in matrices.items()}
    pool = {name: group[0] for name, group in groups.items()}
    pool['uniform'] = tuple(np.linspace(0, len(raw) - 1, group_count).round().astype(int).tolist())
    for seed in geometry['depth_control_seeds']:
        generator = np.random.default_rng(seed)
        bands = np.array_split(np.arange(len(raw)), group_count)
        pool[f'depth_random_{seed}'] = tuple(int(generator.choice(group)) for group in bands)
    if active_pools:
        pool = {name: pool[name] for name in active_pools}

    top = np.argsort(-logits, axis=1, kind='stable')[:, :2]
    ids = np.arange(len(labels))
    folds = list(StratifiedGroupKFold(cfg['normal_folds'], shuffle=True, random_state=cfg['seed']).split(ids, labels, scenes))
    trials = {}
    identity_cfg = geometry.get('identity')
    identity_results, normals = {}, {}
    if identity_cfg:
        pairs, pairing_audit = identity.pair_groups(normal, labels, scenes, top[:, 0], folds,
                                                   identity_cfg['matching_width'], cfg['seed'])

    def trial(row):
        if row in trials:
            return trials[row]
        combo, dims = row
        values = score(train, normal, None, refs, combo, dims, cfg, qp, solver)
        base = values[ids, top[:, 0]]
        second = values[ids, top[:, 1]]
        wrong = values.copy()
        wrong[ids, labels] = np.inf
        hardest = wrong.min(axis=1)
        tprs, aucs = [], []
        for fit, check in folds:
            good = check[top[check, 0] == labels[check]]
            cut = empirical_rate(base[fit], cfg['target_fpr'])
            for alternative in (second[good], hardest[good]):
                tprs.append(np.mean(alternative > cut))
                aucs.append(roc_auc_score(np.r_[np.zeros(len(check)), np.ones(len(alternative))],
                                          np.r_[base[check], alternative]))
        trials[row] = (float(np.mean(tprs)), float(np.mean(aucs)))
        if identity_cfg:
            normals[row] = base
        return trials[row]

    def rank(row):
        tpr, area = trial(row)
        return -tpr, -area, len(row[0]), row

    choices = {}
    coverage = []
    for name, candidates in pool.items():
        balanced, allocations = [], []
        for size in study['subset_sizes']:
            for combo in combinations(candidates, size):
                equal = (width // size,) * size
                if all(train[i].shape[1] >= d for i, d in zip(combo, equal, strict=True)):
                    balanced.append((combo, equal))
                if size in geometry['anchor_dimensions']:
                    major, *secondary = geometry['anchor_dimensions'][size]
                    for anchor in range(size):
                        dims = tuple([*secondary[:anchor], major, *secondary[anchor:]])
                        if sum(dims) != width:
                            raise ValueError('An anchored allocation changed the total dimension budget')
                        if all(train[i].shape[1] >= d for i, d in zip(combo, dims, strict=True)):
                            allocations.append((combo, dims))
        fixed = min(balanced, key=rank)
        adaptive = min(balanced + allocations, key=rank)
        choices[f'{name}_balanced'] = [list(fixed[0]), list(fixed[1])]
        choices[f'{name}_anchor'] = [list(adaptive[0]), list(adaptive[1])]
        coverage.append(dict(pool=name, candidates=[i + 1 for i in candidates], balanced_count=len(balanced),
                             anchored_count=len(allocations), boundaries=list(groups[name][1]) if name in groups else []))
        if identity_cfg and name in identity_cfg['pools']:
            coverage[-1]['normal_pairs'] = pairing_audit
            for row in balanced:
                if row not in identity_results:
                    combo, dims = row
                    identity_results[row] = identity.evaluate(train, normal, refs, combo, dims, labels, normals[row],
                                                              pairs, cfg, score, qp, solver)
            weight = identity_cfg['mixture_weight']
            for mode in ('near', 'random', 'hybrid'):
                def identity_rank(row):
                    stats = identity_results[row]
                    identity_auc = stats['random_auc'] if mode == 'random' else stats['near_auc']
                    p = (1 - weight) * trial(row)[1] + weight * identity_auc if mode == 'hybrid' else identity_auc
                    return -p, *rank(row)

                combo, dims = min(balanced, key=identity_rank)
                choices[f'{name}_identity_{mode}'] = [list(combo), list(dims)]
    rows = [dict(key=format_key(combo, dims), layers=len(combo), proxy_tpr=val[0], proxy_auc=val[1])
            for (combo, dims), val in trials.items()]
    if identity_results:
        lookup = {format_key(*row): stats for row, stats in identity_results.items()}
        headings = tuple(next(iter(lookup.values())))
        rows = [{**row, **{name: lookup.get(row['key'], {}).get(name, '') for name in headings}} for row in rows]
    return choices, rows, coverage, {name: x.tolist() for name, x in matrices.items()}
