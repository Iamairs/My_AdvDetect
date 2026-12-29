"""单个冻结 ResNet18，先锁定所有规则和正常阈值，再对同一批归档图做离线评分。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from functools import lru_cache
import time

import numpy as np
from threadpoolctl import threadpool_limits

import features072 as f
from features072 import check, digest, read, write, stamp, OUT, FROZEN, G, Q, E, TESTS, TAGS, l, a, SEED

NCLASS = 10
GRID = Q["grid"]
BINS = 360 // GRID
D = Q["dimensions_per_layer"]
R = Q["rank"]
A = G["adaptive"]
MAIN = A["primary"]
SCORES = OUT / "scores"
CAL = OUT / "calibration.npz"


def circular(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def exact_delta(a, b):
    # Phoenix stores TargetAz to six decimals. Compare integer microdegrees to
    # keep identical endpoint decisions in the two circular directions.
    unit = 1_000_000
    d = np.abs(np.rint(a * unit).astype(np.int64) - np.rint(b * unit).astype(np.int64))
    return np.minimum(d, 360 * unit - d) / unit


def fit_pca(layers):
    result = []
    for layer in layers:
        x = layer.astype(float)
        check(len(x) > D, "insufficient reference images for 32 principal components")
        mu = x.mean(0)
        centered = x - mu
        _, _, right = np.linalg.svd(centered, full_matrices=False)
        basis = right[:D].T
        sd = np.maximum((centered @ basis).std(0), Q["floor"])
        result.append((mu, basis, sd))
    return result


def subset(y, n, seed):
    # Draw each class permutation once per seed. Prefixes are nested even when n is not a multiple of ten.
    rng = np.random.default_rng(seed)
    order = rng.permutation(NCLASS)
    per_class = np.full(NCLASS, n // NCLASS)
    per_class[order[: n % NCLASS]] += 1
    selected = []
    for c, k in enumerate(per_class):
        idx = rng.permutation(np.flatnonzero(y == c))
        check(len(idx) >= k, "short class")
        selected.extend(idx[:k])
    idx = np.sort(selected)
    check(
        len(np.unique(idx)) == n and np.array_equal(np.bincount(y[idx], minlength=NCLASS), per_class),
        "nested sample",
    )
    return idx


@dataclass(frozen=True)
class Rule:
    kind: str
    arg: int = 0
    gap: int = 0
    bias: int = 0
    rep: int = 0

    @property
    def key(self):
        return "_".join(str(v) for v in asdict(self).values())


@dataclass(frozen=True)
class Bank:
    family: str
    n: int
    seed: int = 0

    @property
    def key(self):
        return f"{self.family}_{self.n}_{self.seed}"

    def rows(self, y):
        if self.family in ("full", "old512", "old512fixed"):
            check(len(y) == self.n, "gallery size")
            return np.arange(self.n)
        return subset(y, self.n, self.seed)

    def rules(self):
        out = [Rule("nearest", k) for k in G["neighbors"]]
        out.extend([Rule("adaptive", v) for v in A["degrees"]])
        out.extend([Rule("typical", MAIN), Rule("all"), Rule("tight", MAIN)])
        if self.family == "full":
            for gap in G["exclusions"]:
                out.extend(Rule("nearest", k, gap=gap) for k in G["gap_neighbors"])
                out.append(Rule("adaptive", MAIN, gap=gap))
                out.extend(Rule("random_drop", A["max"], gap=gap, rep=seed) for seed in G["placebo_seeds"])
            for b in G["angle_biases"]:
                for signed in [b, -b] if b != 180 else [b]:
                    out.append(Rule("nearest", A["max"], bias=signed))
            out.extend(Rule("shuffle", A["max"], rep=seed) for seed in G["shuffle_seeds"])
        check(len(set(out)) == len(out), "rule ID collision")
        return out


def banks():
    yield Bank("full", 2334)
    yield Bank("old512", 512)
    yield Bank("old512fixed", 512)
    for n in G["sizes"]:
        for seed in G["seeds"]:
            yield Bank("nested", n, seed)
            if n in G["refit"]:
                yield Bank("refit", n, seed)


def query_features(tags):
    samples = [f.get(t) for t in tags]
    sizes = [len(s["pred"]) for s in samples]
    layers = [np.vstack(values) for values in zip(*[f.blocks(s) for s in samples], strict=True)]
    pred, angle = [np.concatenate([s[k] for s in samples]) for k in ("pred", "az")]
    check(np.all((pred >= 0) & (pred < NCLASS)) and np.all(np.isfinite(angle)), "invalid query")
    return layers, pred, angle, sizes


class Space:
    """Apply a single frozen PCA to each bank and query. Nested comparisons only change eligible rows."""

    def __init__(self, tags):
        self.train = f.get("train")
        self.original = f.get("original512")
        self.layers, self.pred, self.angle, self.sizes = query_features(tags)
        self.pca = f.original_pca()
        self.all_x = f.project(f.blocks(self.train), self.pca)
        self.all_z = f.project(self.layers, self.pca)
        self.tags = tags

    def build(self, bank):
        use_small = bank.family in ("old512", "old512fixed")
        records = self.original if use_small else self.train
        idx = bank.rows(records["label"])
        if bank.family in ("refit", "old512"):
            layers = [x[idx] for x in f.blocks(records)]
            pca = fit_pca(layers)
            x, z = f.project(layers, pca), f.project(self.layers, pca)
        else:
            x = f.project(f.blocks(records), self.pca) if use_small else self.all_x[idx]
            z = self.all_z
        check(z.shape[1] == x.shape[1] == 3 * D, "dimension")
        return Gallery(x, records["label"][idx], records["az"][idx], z, self.pred, self.angle, idx)


def principal(x):
    # Fewer than four images cannot support three centred directions.
    # k=1 is distance to one reference only, k=2 or 3 is a reduced-rank stress test.
    mean = x.mean(0)
    num = min(len(x) - 1, R)
    if num == 0:
        return mean, np.empty((0, x.shape[1])), np.empty(0)
    v = x - mean
    _, s, right = np.linalg.svd(v, full_matrices=False)
    return mean, right[:num], Q["sigma"] * s[:num] / np.sqrt(len(x) - 1)


def residual(query, geometry):
    mean, basis, limit = geometry
    delta = query - mean
    total = np.einsum("ij,ij->i", delta, delta)
    proj = delta @ basis.T
    perpendicular = np.maximum(0, total - (proj * proj).sum(1))
    over = np.maximum(np.abs(proj) - limit, 0)
    return (perpendicular + (over * over).sum(1)) / query.shape[1]


class Gallery:
    def __init__(self, x, labels, train_az, query, pred, angle, idx):
        self.x = x
        self.labels = labels
        self.az = train_az
        self.query = query
        self.pred = pred
        self.angle = angle
        self.idx = idx
        self.group = [np.flatnonzero(labels == c) for c in range(NCLASS)]
        self.ranked = {}
        self.random = {}
        self.num_in = {}
        self.geom = lru_cache(maxsize=6000)(lambda ids: principal(x[np.frombuffer(ids, dtype=np.int32)]))
        grid = np.arange(BINS) * GRID
        self.keys = pred * BINS + l.bins(angle)
        self.lookup = {}
        counts = []
        for c, rows in enumerate(self.group):
            diff = circular(grid[:, None], self.az[rows][None, :])
            order = np.argsort(diff, axis=1, kind="stable")
            self.ranked[c] = rows[order]
            n = np.sum(diff <= MAIN, axis=1)
            counts.extend(np.minimum(len(rows), np.clip(n, A["min"], A["max"])))
            for radius in A["degrees"]:
                self.num_in[c, radius] = (diff <= radius).sum(1)
        # Fixed K with the training grid's median adaptive count, no evaluation labels needed.
        self.typical = int(np.rint(np.median(counts)))
        for key in np.unique(self.keys):
            self.lookup[int(key)] = np.flatnonzero(self.keys == key)
        self.unique, self.inverse = np.unique(
            np.column_stack([self.pred, angle]), axis=0, return_inverse=True
        )
        self.inverse = self.inverse.reshape(-1)
        self.by_class = {}
        for c in range(NCLASS):
            ids = np.flatnonzero(self.unique[:, 0] == c)
            if not len(ids):
                continue
            q = self.unique[ids, 1]
            bins = l.bins(q)
            self.by_class[c] = (ids, q, bins)

    def permutation(self, seed):
        if seed not in self.random:
            rng = np.random.default_rng(seed)
            perm = np.arange(len(self.x))
            for rows in self.group:
                perm[rows] = rng.permutation(rows)
            self.random[seed] = perm
        return self.random[seed]

    @staticmethod
    def choose(n, near, r):
        if r.kind == "all":
            return n
        if r.kind == "tight":
            return min(n, A["max"], max(1, int(near)))
        if r.kind == "adaptive":
            return min(n, A["max"], max(A["min"], int(near)))
        return min(n, r.arg)

    def groups(self, r):
        """Ranking uses the historical 5° grid. The exact-angle exclusion has priority over ranking."""
        if r.gap:
            yield from self.gap_groups(r)
            return
        for key, queries in self.lookup.items():
            c, b = divmod(key, BINS)
            if r.kind == "all":
                yield queries, self.group[c]
                continue
            centre = (b + r.bias // GRID) % BINS
            rows = self.ranked[c][centre]
            near = self.num_in[c, r.arg][centre] if r.kind in ("adaptive", "tight") else 0
            k = min(len(rows), self.typical) if r.kind == "typical" else self.choose(len(rows), near, r)
            ids = rows[:k]
            if r.kind == "shuffle":
                ids = self.permutation(r.rep)[ids]
            yield queries, ids

    def gap_groups(self, r):
        # Match random removal to the actual count missing at that class and exact azimuth.
        codes = np.empty(len(self.unique), dtype=np.int64)
        sets = []
        for c, (ids, q, bins) in self.by_class.items():
            ranked = self.ranked[c][bins]
            forbidden = exact_delta(q[:, None], self.az[ranked]) < r.gap
            remove = forbidden.sum(1)
            if r.kind == "random_drop":
                perm = self.permutation(r.rep)[self.group[c]]
                priority = np.empty(len(self.x), dtype=int)
                priority[perm] = np.arange(len(perm))
                forbidden = priority[ranked] < remove[:, None]
                check(np.array_equal(forbidden.sum(1), remove), "unmatched random removal")
            # For r.gap>=5, the surviving references may lie beyond the adaptive radius.
            eligible = np.where(forbidden, ranked.shape[1], np.arange(ranked.shape[1]))
            cap = A["max"] if r.kind == "adaptive" else r.arg
            check(np.min(ranked.shape[1] - remove) >= cap, "insufficient support after deliberate gap")
            pos = np.sort(eligible, axis=1)[:, :cap]
            picked = np.take_along_axis(ranked, pos, axis=1)
            if r.kind == "adaptive":
                close = (circular(self.az[picked], bins[:, None] * GRID) <= r.arg).sum(1)
                k = np.clip(close, A["min"], cap)
                picked[np.arange(cap)[None, :] >= k[:, None]] = -1
            if r.kind != "random_drop":
                check(
                    np.all((picked < 0) | (exact_delta(self.az[picked], q[:, None]) >= r.gap)),
                    "gap violation",
                )
            variants, inv = np.unique(picked, axis=0, return_inverse=True)
            codes[ids] = inv.reshape(-1) + len(sets)
            sets.extend(row[row >= 0] for row in variants)
        grouping = codes[self.inverse]
        order = np.argsort(grouping, kind="stable")
        numbers, starts = np.unique(grouping[order], return_index=True)
        for j, rows in zip(numbers, np.split(order, starts[1:]), strict=True):
            yield rows, sets[j]

    def scores(self, r):
        # Coverage is recorded per query. Actual angle and quantized bin distances are both retained.
        out = np.full((len(self.query), 5), np.nan)
        for queries, rows in self.groups(r):
            check(
                len(rows) > 0 and np.all(self.labels[rows] == self.pred[queries[0]]), "wrong class or empty"
            )
            # One factorisation per unique set. Ordering is by angle except for the all-class control.
            ids = np.sort(rows).astype(np.int32).tobytes()
            out[queries, 0] = residual(self.query[queries], self.geom(ids))
            out[queries, 1] = len(rows)
            delta = exact_delta(self.angle[queries, None], self.az[rows][None, :])
            out[queries, 2] = delta.min(1)
            out[queries, 3] = delta.max(1)
            grid = l.bins(self.angle[queries]) * GRID
            out[queries, 4] = circular(grid[:, None], self.az[rows][None, :]).max(1)
        check(np.isfinite(out).all() and out[:, 0].min() >= 0, "nonfinite score")
        return out


def run_bank(space, bank):
    det = space.build(bank)
    values = {}
    for r in bank.rules():
        values[r.key] = det.scores(r)
    det.geom.cache_clear()
    return values, dict(rows=f.z.hash_array(det.idx), typical=det.typical)


def anchors(bank, values, space):
    if bank.family not in ("full", "old512"):
        return
    expected = "aspect" if bank.family == "full" else "aspect_512"
    col = values[Rule("nearest", 32).key][:, 0]
    for tag, score in zip(space.tags, np.split(col, np.cumsum(space.sizes)[:-1]), strict=True):
        q = a.load(SEED, tag)
        prev = l.load_group(tag, q)
        np.testing.assert_allclose(score, prev[expected], rtol=1e-10, atol=1e-10)


def input_signature():
    return dict(source=f.sign(), normal=digest(OUT / "normal.json"))


def calibrate():
    f.archive()
    f.verified_normal()
    if FROZEN.exists():
        f.lock()
        print("Normal thresholds already frozen")
        return
    space = Space(["cal"])
    start = stamp()
    tick = time.monotonic()
    files, config, limits = {}, {}, {}
    for i, b in enumerate(banks()):
        values, meta = run_bank(space, b)
        anchors(b, values, space)
        config[b.key] = dict(**asdict(b), **meta)
        for key, v in values.items():
            name = b.key + "__" + key
            files[name] = v[:, 0].copy()
            limits[name] = [l.cutoff(v[:, 0], rate) for rate in E["nominal_fpr"]]
        if i < 3 or i % 8 == 0:
            print(i, b.key, len(limits), "rules", round(time.monotonic() - tick, 2), "s", flush=True)
    check(len(config) == len(list(banks())) and len(files) == len(limits), "duplicate ID")
    f.pack(CAL, files, input_signature())
    write(
        FROZEN,
        dict(
            **input_signature(),
            start=start,
            at=stamp(),
            calibration=digest(CAL),
            config=config,
            limits=limits,
        ),
    )
    f.lock()
    print("Frozen", len(config), "banks", len(limits), "rules", digest(FROZEN), flush=True)


def score_path(b):
    return SCORES / (b.key + ".npz")


def read_scores(b, base):
    target = score_path(b)
    meta = read(target.with_suffix(".json"))
    check(meta["freeze"] == base and meta["bank"] == asdict(b) and meta["tags"] == TAGS, "scoring metadata")
    check(meta["inputs"] == digest(OUT / "evaluation.json"), "feature binding")
    values = f.unpack(target)
    check(list(values) == [r.key for r in b.rules()], "rules")
    return values


def evaluate():
    f.archive()
    f.verified_evaluation()
    lock = f.lock()
    base = digest(FROZEN)
    space = Space(TAGS)
    start = time.monotonic()
    outputs = {}
    for i, b in enumerate(banks()):
        target = score_path(b)
        if target.with_suffix(".json").exists():
            values = read_scores(b, base)
        else:
            values, meta = run_bank(space, b)
            check(lock["config"][b.key] == dict(**asdict(b), **meta), "reference change")
            anchors(b, values, space)
            check(all(b.key + "__" + k in lock["limits"] for k in values), "unknown cutoff")
            f.pack(
                target,
                values,
                dict(
                    bank=asdict(b),
                    freeze=base,
                    inputs=digest(OUT / "evaluation.json"),
                    tags=TAGS,
                    sizes=space.sizes,
                    fields=["score", "n", "nearest", "farthest", "grid_farthest"],
                ),
            )
        outputs[b.key] = digest(target)
        if i < 3 or i % 8 == 0:
            print(i, b.key, round(time.monotonic() - start, 2), "s", flush=True)
    write(
        OUT / "scored.json",
        dict(
            freeze=base,
            inputs=digest(OUT / "evaluation.json"),
            outputs=outputs,
            at=stamp(),
            tags=TAGS,
            sizes=space.sizes,
            tests=TESTS,
        ),
    )
    print("Complete", len(outputs), "banks", sum(space.sizes), "rows", stamp(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("calibrate", "evaluate"))
    args = parser.parse_args()
    f.z.setup(SEED)
    with threadpool_limits(1, user_api="blas"):
        if args.step == "calibrate":
            calibrate()
        else:
            evaluate()
