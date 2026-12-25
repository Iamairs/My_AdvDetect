"""Pair methods and conditions by scene, including variability in held calibration quantiles."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from base048 import OUT, P, TAGS, table, require
from confirm048 import Q, METHODS, load_result


def resample(base, protocol):
    rng = np.random.default_rng(P["seed"])
    weights, groups = {}, {}
    for f in protocol:
        s = np.unique(base["scene"][base["fold"] == f])
        n = len(s)
        weights[f] = rng.multinomial(n, np.full(n, 1/n), size=P["bootstrap"]).astype(np.int32)
        groups[f] = {v:i for i, v in enumerate(s)}
    return weights, groups


def draw_thresholds(score, idx, weights, alpha):
    order = np.argsort(score)
    cum = weights[:, idx[order]].cumsum(axis=1, dtype=np.int32)
    rank = np.ceil((1-alpha)*(cum[:, -1]+1))
    require(np.all(rank <= cum[:, -1]), "too few calibration items")
    return score[order[(cum >= rank[:, None]).argmax(1)]]


def counts(score, idx, weights, limits):
    # Group cumulative hit counts at each distinct bootstrapped cutoff.
    levels, col = np.unique(limits, return_inverse=True)
    g = weights.shape[1]
    by_scene = np.stack([np.bincount(idx, score > t, minlength=g) for t in levels])
    return (by_scene[col]*weights).sum(1), weights @ np.bincount(idx, minlength=g).astype(np.int32)


def grouped(a, f, mapping, positive=False):
    i = a["fold"] == f
    if positive:
        i &= a["success"]
    idx = np.array([mapping[f][x] for x in a["scene"][i]])
    return i, idx


def bootstrap(items, m, protocol, weights, mapping, alpha):
    clean = items["normal"]
    total = np.zeros((len(TAGS)+1, 2, P["bootstrap"]))
    for f, g in protocol.items():
        i, idx = grouped(clean, g, mapping)
        t = draw_thresholds(clean[m][i], idx, weights[g], alpha)
        for j, name in enumerate([*TAGS, "normal"]):
            a = items[name]
            i, idx = grouped(a, f, mapping, name != "normal")
            total[j] += counts(a[m][i], idx, weights[f], t)
    rate = total[:, 0]/total[:, 1]
    return np.stack((rate[:-1].mean(0), rate[-1]))


def ci(b):
    q = (1-Q["bootstrap_level"])/2
    return np.quantile(b, [q, 1-q])


def report(items, prefix, protocol, methods=METHODS, refs=Q["pair_refs"]):
    weights, mapping = resample(items["normal"], protocol)
    scores = pd.read_csv(OUT/(prefix+"_summary.csv"), encoding="utf-8").set_index("method")
    rows = []
    for suffix, alpha in (("", P["alpha"]), ("1", Q["alpha_low"])):
        dist = {k: bootstrap(items, k, protocol, weights, mapping, alpha) for k in methods}
        for k in methods:
            for ref in [None, *refs]:
                if ref == k:
                    continue
                delta = dist[k] if not ref else dist[k]-dist[ref]
                for j, metric in enumerate(("tpr"+suffix, "normal"+suffix)):
                    point = scores.loc[k, metric]-(scores.loc[ref, metric] if ref else 0)
                    lo, hi = ci(delta[j])
                    rows.append(dict(method=k, ref=ref or "absolute", metric=metric,
                                     point=point, lo=lo, hi=hi))
    results = table(prefix+"_intervals", rows)
    print(results[(results.method.isin(Q["focus"])) & results.ref.isin(["absolute","max_z_gap","b_pos_pred"])
                  & results.metric.isin(["tpr","tpr1"])].round(5).to_string(index=False))


if __name__ == "__main__":
    items = {k: load_result(k) for k in ("normal", *TAGS)}
    with threadpool_limits(Q["work_threads"]):
        report(items, "confirm", Q["protocols"]["confirm"])
