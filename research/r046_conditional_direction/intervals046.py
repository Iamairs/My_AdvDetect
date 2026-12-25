"""Cluster bootstrap over the same ParentScene draws for all methods and conditions."""

import argparse
import numpy as np
from capture import S, scores_for
from metrics046 import GROUPS, METHODS, score, thresholds, cutoff, table
from study import P, MODELS, TAGS, OUT, require


def draws(scene):
    count = len(np.unique(scene))
    rng = np.random.default_rng(S["bootstrap_seed"])
    return rng.multinomial(count, np.full(count, 1 / count), S["bootstrap_draws"]).astype(np.int16)


def weighted_cutoffs(normal, levels, samples):
    """Largest empirical TPR with FPR <= alpha. Tied observations stay together."""
    order = np.argsort(normal, kind="stable")
    result = []
    for batch in np.array_split(samples, max(1, len(samples) // 200)):
        cum = batch[:, levels[order]].cumsum(1, dtype=np.int32)
        target = cum[:, -1] - np.floor(P["alpha"] * cum[:, -1]).astype(int)
        result.append(normal[order[(cum >= target[:, None]).argmax(1)]])
    return np.concatenate(result)


def ratio(flag, group, weights):
    n = np.bincount(group, minlength=weights.shape[1])
    hits = np.bincount(group, flag, minlength=weights.shape[1])
    return (weights @ hits) / (weights @ n.astype(float))


def roc_draws(z, c, group, samples):
    order = np.argsort(z, kind="stable")
    idx = np.searchsorted(z[order], c, side="right")
    out = []
    for batch, cut in zip(np.array_split(samples, max(1, len(c) // 200)),
                          np.array_split(idx, max(1, len(c) // 200))):
        cum = batch[:, group[order]].cumsum(1, dtype=np.int32)
        rejected = np.where(cut == 0, 0, cum[np.arange(len(cut)), cut-1])
        out.append(1 - rejected / cum[:, -1])
    return np.concatenate(out)


def interval(a):
    return np.quantile(a, [.025, .975])


def comparisons(name, matrix):
    out = []
    for ref in METHODS:
        if ref == "standard":
            continue
        for group, tags in {**GROUPS, **{t: [t] for t in TAGS}}.items():
            if any((ref, t) not in matrix for t in tags):
                continue
            left = np.mean([matrix["standard", t] for t in tags], axis=0)
            right = np.mean([matrix[ref, t] for t in tags], axis=0)
            for i, style in enumerate(["fixed", "roc5"]):
                diff = left[i] - right[i]
                low, high = interval(diff[1:])
                slo, shi = interval(left[i, 1:])
                out.append(dict(model=name, reference=ref, group=group, protocol=style,
                                tpr=left[i, 0], low=slo, high=shi, baseline=right[i, 0],
                                difference=diff[0], diff_low=low, diff_high=high))
    return out


def estimate(names, target=OUT):
    all_data, rows, neg = [], [], []
    scene0 = None
    for name in names:
        normal = scores_for(name, "normal")
        ext = scores_for(name, "external")
        scenes, group = np.unique(normal["scene"], return_inverse=True)
        if scene0 is None:
            scene0 = scenes
        require(np.array_equal(scene0, scenes), "different scenes")
        w = draws(scenes)
        scene_ext = np.searchsorted(scenes, ext["scene"])
        require(np.array_equal(scenes[scene_ext], ext["scene"]), "external")
        data = {tag: scores_for(name, tag) for tag in TAGS}
        matrix = {}
        for method in METHODS:
            cal = thresholds(normal, method)
            clean = score(normal, method)
            for k, a, g in [("normal", normal, group), ("external", ext, scene_ext)]:
                flag = score(a, method) > cal[a["fold"]]
                lo, hi = interval(ratio(flag, g, w))
                neg.append(dict(model=name, method=method, role=k, fpr=flag.mean(), low=lo, high=hi))
            limits = {}
            for tag, a in data.items():
                if method not in a:
                    continue
                ids = a["ids"]
                key = ids.tobytes()
                if key not in limits:
                    limits[key] = (cutoff(clean[ids], False), weighted_cutoffs(clean[ids], group[ids], w))
                c, samples = limits[key]
                sel = a["success"]
                z = score(a, method)[sel]
                g = group[ids][sel]
                hit = z > cal[a["fold"][sel]]
                fixed = np.r_[hit.mean(), ratio(hit, g, w)]
                roc = np.r_[(z > c).mean(), roc_draws(z, samples, g, w)]
                matrix[method, tag] = np.stack([fixed, roc])
        rows.extend(comparisons(name, matrix))
        all_data.append(matrix)
        print("scene intervals", name, flush=True)
    mean = {k: np.mean([r[k] for r in all_data], axis=0) for k in all_data[0]}
    rows.extend(comparisons("mean", mean))
    table("intervals", rows, target)
    table("fpr_intervals", neg, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    names = parser.parse_args().models
    estimate(names, OUT / "interim" if names != MODELS else OUT)
