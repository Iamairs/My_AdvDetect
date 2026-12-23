"""Local linear normal models. No labels, scores on other queries or attacks are used here."""

import numpy as np
from common import CFG, S, D, EPS, circular, weights_from_distance


def grid(angle):
    return np.rint(angle / CFG["grid"]).astype(int) % (360 // CFG["grid"])


def by_key(keys):
    idx = np.argsort(keys.ravel(), kind="stable")
    uniq, at = np.unique(keys.ravel()[idx], return_index=True)
    for key, sub in zip(uniq, np.split(idx, at[1:])):
        yield key, np.unravel_index(sub, keys.shape)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def norm(a):
    return dot(a, a)


def sq(a, m):
    return dot(a @ m, a)


class LocalModel:
    """One fixed view and candidate class. Each sample row uses one common identity."""

    def __init__(self, key, bank, ref):
        k = CFG["neighbors"]
        bins = 360 // CFG["grid"]
        cls, theta = divmod(key, bins)
        ids = np.flatnonzero(bank["groups"] == cls)
        delta = circular(bank["az"][ids], theta * CFG["grid"])
        rank = np.argsort(delta, kind="stable")[:k]
        w = np.exp(-0.5 * (delta[rank] / CFG["bandwidth"]) ** 2)
        w /= w.sum()
        idx = ids[rank]
        mats = []
        for l in range(3):
            data = bank[f"lib{l}"][idx]
            mu = w @ data
            Z = (data - mu) * np.sqrt(w[:, None] / data.shape[1])
            _, s, v = np.linalg.svd(Z, full_matrices=False)
            reg = (s @ s) / (k - 1) + EPS / data.shape[1]
            rho = s**2 / (s**2 + reg)
            mats.append((mu, Z, v, rho))
        self.mats = mats
        self.H = sum(Z @ Z.T for _, Z, _, _ in mats)
        self.ridge = np.trace(self.H) / (k - 1) + EPS
        self.inverse = np.linalg.inv(self.H + self.ridge * np.eye(k))
        self.gmean = w @ ref[idx].astype(float)
        g = (ref[idx] - self.gmean) * np.sqrt(w[:, None])
        # Give the appearance block the same local reference energy as the three feature blocks.
        self.gamma = np.trace(self.H) / max((g * g).sum(), EPS)
        self.G = g
        self.metric = self.gamma * (g @ g.T)
        self.prior = np.linalg.inv(self.metric + self.ridge * np.eye(k))
        self.fused = np.linalg.inv(self.metric + self.H + self.ridge * np.eye(k))
        self.key = key

    def components(self, x):
        # Each term is in squared coordinates per retained dimension.
        raw = []
        remove = []
        hard = []
        expected = []
        correlations = []
        for z, (mu, Z, v, rho) in zip(x, self.mats):
            q = (z - mu) / np.sqrt(z.shape[1])
            dist = norm(q)
            a = (q @ v.T) ** 2
            raw.append(dist)
            remove.append(a @ rho)
            hard.append(a[:, : D["hard_rank"]].sum(1))
            expected.append(dist * rho.sum() / z.shape[1])
            correlations.append(q @ Z.T)
        return [np.column_stack(a) for a in (raw, remove, hard, expected)] + [correlations]

    def evaluate(self, x, g):
        raw, rem, hard, expected, corr = self.components(x)
        d = raw.sum(1)
        a = sum(corr)
        b = self.gamma * (g - self.gmean) @ self.G.T
        pooled = d - sq(a, self.inverse)
        # Min over shared coefficients with appearance minus the appearance-only fit.
        conditioned = d - sq(a + b, self.fused) + sq(b, self.prior)
        scores = dict(
            original=(raw - rem).mean(1),
            distance=raw.mean(1),
            hard3=(raw - hard).mean(1),
            isotropic=(raw - expected).mean(1),
            joint=pooled / 3,
            conditional=conditioned / 3,
        )
        # Controls preserve each marginal spectrum. Only the correspondence is removed.
        rng = np.random.default_rng([D["seed"], self.key])
        for rep in range(D["null_repeats"]):
            perm = rng.permutation(len(self.G))
            gm = self.metric[np.ix_(perm, perm)]
            inv = np.linalg.inv(gm + self.H + self.ridge * np.eye(len(perm)))
            scores[f"unpaired{rep}"] = (d - sq(a + b[:, perm], inv) + sq(b, self.prior)) / 3
            random = 0.0
            for z, (mu, Z, v, rho) in zip(x, self.mats):
                # Random orthogonal frame, same eigenvalues as the original discount.
                random_v = np.linalg.qr(rng.standard_normal(v.T.shape), mode="reduced")[0]
                random += ((z - mu) @ random_v) ** 2 @ rho / z.shape[1]
            scores[f"random{rep}"] = (d - random) / 3
        return scores

    def basic(self, x):
        out = 0.0
        for z, (mu, Z, v, rho) in zip(x, self.mats):
            q = z - mu
            out += (norm(q) - (q @ v.T) ** 2 @ rho) / z.shape[1]
        return out / 3


class Library:
    def __init__(self, bank, ref):
        self.bins = 360 // CFG["grid"]
        self.models = [
            LocalModel(key, bank, ref) for key in range(self.bins * len(np.unique(bank["groups"])))
        ]
        self.bank = bank
        self.ref = ref

    def score(self, x, candidates, angle, g=None):
        az = grid(angle)
        if az.ndim == 1:
            az = az[:, None]
        keys = candidates * self.bins + az
        out = {}
        for key, (rows, col) in by_key(keys):
            model = self.models[key]
            z = [a[rows] for a in x]
            values = {"original": model.basic(z)} if g is None else model.evaluate(z, g[rows])
            for k, value in values.items():
                if k not in out:
                    out[k] = np.empty_like(keys, dtype=float)
                out[k][rows, col] = np.maximum(value, 0)
        return out

    def angle_estimate(self, g):
        # Classifier-independent. Uses only the 24 x 24 pooled image and training azimuths.
        k = S["angular_neighbors"]
        indices = []
        ds = []
        for chunk in np.array_split(g, max(1, int(np.ceil(len(g) / 512)))):
            dist = 1 - chunk @ self.ref.T
            top = np.argpartition(dist, k - 1, axis=1)[:, :k]
            x = np.take_along_axis(dist, top, axis=1)
            rank = x.argsort(axis=1, kind="stable")
            ds.append(np.take_along_axis(x, rank, axis=1))
            indices.append(np.take_along_axis(top, rank, axis=1))
        ids = np.vstack(indices)
        w = weights_from_distance(np.vstack(ds))
        angles = self.bank["az"][ids]
        centers = np.arange(self.bins) * CFG["grid"]
        likelihood = (
            w[:, :, None]
            * np.exp(-0.5 * (circular(angles[:, :, None], centers) / S["angle_bandwidth"]) ** 2)
        ).sum(1)
        return angles[:, 0], likelihood, ids[:, 0]


def view_scores(x, logits, views, means, spread):
    # Compare central response to the mean of four symmetric translations.
    response = np.column_stack([norm(z - a) / z.shape[1] for z, a in zip(x, means)])
    raw = response.mean(1)
    flat = spread.mean(1)
    return dict(
        view=raw,
        relative_view=raw / (flat + EPS),
        neighbor_spread=flat,
        view_logits=norm(logits - views.mean(1)) / logits.shape[1],
        view_early=response[:, 0],
        view_middle=response[:, 1],
        view_late=response[:, 2],
    )


def fusion(a, b, n):
    # The first n queries are the disjoint 200 clean scaling images.
    return (a / np.maximum(np.median(a[:n]), EPS) + b / np.maximum(np.median(b[:n]), EPS)) / 2
