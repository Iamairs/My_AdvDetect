"""Cross-layer preservation of distances to the same azimuth-near reference images."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from settings import OPT

C = OPT["relations"]
FLOOR = C["noise_floor"]


def standardize(dist):
    """Normalize distances within one image and layer; constant rows carry zero evidence."""
    v = dist - dist.mean(axis=1, keepdims=True)
    return v / np.maximum(np.sqrt(np.mean(v**2, axis=1, keepdims=True)), FLOOR)


def disagreement(a, b):
    # Both vectors are already centered with unit RMS. A flat vector is assigned correlation 0.
    return 1 - np.clip(np.mean(a * b, axis=1), -1, 1)


def scramble(az, groups, seed):
    """Permute reference azimuth *within* class, holding features and data rows fixed."""
    rng = np.random.default_rng(seed)
    out = az.copy()
    for c in np.unique(groups):
        k = np.flatnonzero(groups == c)
        out[k] = rng.permutation(az[k])
    return out


def select(ref_az, groups, az, *, balanced=False, predicted=None, k=None):
    """Bank-only lookup. No ground-truth label of the test sample enters a score."""
    k = C["neighbors"] if k is None else k
    az = np.asarray(az, dtype=float) % 360
    # Unique exact query angles recur across paired images. Reuse the lookup only.
    if predicted is None:
        unique, inv = np.unique(az, return_inverse=True)
        requested = None
    else:
        pairs, inv = np.unique(np.column_stack([az, predicted]), axis=0, return_inverse=True)
        unique, requested = pairs.T
    result = []
    for left in range(0, len(unique), 512):
        q = unique[left : left + 512]
        delta = np.abs((q[:, None] - ref_az + 180) % 360 - 180)
        if balanced:
            parts = []
            for group in np.unique(groups):
                valid = np.flatnonzero(groups == group)
                order = np.argsort(delta[:, valid], kind="stable")[:, : C["per_group"]]
                parts.append(valid[order])
            top = np.concatenate(parts, axis=1)
        else:
            if requested is not None:
                delta[groups[None, :] != requested[left : left + len(q), None]] = np.inf
            top = np.argsort(delta, kind="stable")[:, :k]
            if not np.isfinite(np.take_along_axis(delta, top, axis=1)).all():
                raise ValueError("Too few references in class")
            # Columns are keyed by reference class and within-class angular rank for regression.
            top = np.take_along_axis(top, np.argsort(groups[top], kind="stable"), axis=1)
        result.append(top)
    return np.concatenate(result)[inv.ravel()]


def distances(x, ref, index):
    """Corresponding Euclidean distances without a dense query-by-all-references array."""
    out = np.empty(index.shape, dtype=np.float64)
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        d = ref[index[sl]].astype(float, copy=False) - x[sl, None, :].astype(float, copy=False)
        out[sl] = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
    return out


def profiles(layers, bank_layers, index, slots=(0, 1, 2)):
    return [standardize(distances(layers[j], bank_layers[j], index)) for j in slots]


@dataclass
class RelationFits:
    shallow: np.ndarray
    middle: np.ndarray
    deep: np.ndarray
    balanced_in: np.ndarray | None = None
    balanced_out: np.ndarray | None = None

    def mappings(self, train, query, *, only_primary=False, parameters=None):
        """Learn only on the disjoint regular normal fold; there is no test-time centering."""
        maps = {"rel_ridge": (self.shallow, self.deep)}
        if not only_primary:
            maps["rel_joint"] = (np.column_stack([self.shallow, self.middle]), self.deep)
            if self.balanced_in is not None:
                maps["rel_balanced_ridge"] = (self.balanced_in, self.balanced_out)
        out = {}
        for tag, (a, b) in maps.items():
            reg = Ridge(alpha=C["ridge"], solver="cholesky").fit(a[train], b[train])
            out[tag] = np.mean(np.square(b[query] - reg.predict(a[query])), axis=1)
            if parameters is not None:
                parameters[tag + "_coef"] = reg.coef_
                parameters[tag + "_intercept"] = reg.intercept_
        return out


def scores(x, raw, projected_bank, raw_bank, ref_az, groups, az, pred, *, simple=False):
    index = select(ref_az, groups, az)
    early, mid, deep = profiles(x, projected_bank, index)
    out = {"rel_pearson": disagreement(early, deep)}
    ra, rb = (standardize(rankdata(v, axis=1, method="average")) for v in (early, deep))
    out["rel_rank"] = disagreement(ra, rb)
    fits = RelationFits(early, mid, deep)
    details = dict(references=index.astype(np.int16), early=early, middle=mid, deep=deep)
    if simple:
        return out, fits, details
    out["rel_early_mid"] = disagreement(early, mid)
    out["rel_mid_late"] = disagreement(mid, deep)
    out["rel_raw"] = disagreement(*profiles(raw, raw_bank, index, (0, 2)))
    balanced = select(ref_az, groups, az, balanced=True)
    fits.balanced_in, fits.balanced_out = profiles(x, projected_bank, balanced, (0, 2))
    out["rel_balanced"] = disagreement(fits.balanced_in, fits.balanced_out)
    own = select(ref_az, groups, az, predicted=pred)
    out["rel_own"] = disagreement(*profiles(x, projected_bank, own, (0, 2)))
    for seed in C["permute_seeds"]:
        # A single common permutation is invisible to a refitted linear regressor.
        # Apply the mismatched order only to direct correlations, not to that regressor.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(index.shape[1])
        out[f"rel_unpaired_{seed}"] = disagreement(early, deep[:, perm])
        out[f"rank_unpaired_{seed}"] = disagreement(ra, rb[:, perm])
        shuffled = select(scramble(ref_az, groups, seed), groups, az)
        a, b = profiles(x, projected_bank, shuffled, (0, 2))
        out[f"rel_aznull_{seed}"] = disagreement(a, b)
        sa, sb = (standardize(rankdata(v, axis=1, method="average")) for v in (a, b))
        out[f"rank_aznull_{seed}"] = disagreement(sa, sb)
        fixed = rng.choice(len(ref_az), size=C["neighbors"], replace=False)
        fixed = np.broadcast_to(fixed, index.shape)
        out[f"rel_fixed_{seed}"] = disagreement(*profiles(x, projected_bank, fixed, (0, 2)))
    details.update(balanced_in=fits.balanced_in, balanced_out=fits.balanced_out)
    return out, fits, details
