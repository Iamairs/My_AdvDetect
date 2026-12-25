"""Use identical swap responses and the same set of class pairs in the magnitude controls."""
import argparse
import numpy as np
import yaml

from common051 import Q, OUT, TAGS, E, data, require, HERE, save_table, select_images, setup
from scores051 import read_scores, score_file, score_batch
from capture051 import load
from order051 import trained, predict
from evaluate051 import thresholds, summarize
from diagnose051 import auc

C = yaml.safe_load((HERE/"checks.yaml").read_text("utf-8"))
K = max(Q["counts"])


def magnitudes(z, delta):
    # Subtraction commutes with averaging. The largest absolute mean change across class
    # pairs is the range of the ten average logit changes.
    mu = delta.mean(1, dtype=float)
    winner = np.argmax(z, axis=1)
    idx = np.arange(len(z))
    var = delta.var(1, dtype=float)
    cov = np.einsum("nki,nkj->nij", delta, delta, dtype=float)/delta.shape[1] - mu[:, :, None]*mu[:, None, :]
    denom = var[:, :, None]+var[:, None, :]-2*cov
    c = z.shape[1]
    denom[:, np.arange(c), np.arange(c)] = 0
    std = np.sqrt(np.maximum(denom, 0))
    shift = mu[:, :, None]-mu[:, None, :]
    avg_ratio = np.divide(shift, std, out=np.zeros_like(shift), where=std > 0)
    avg_ratio[:, np.arange(c), np.arange(c)] = -np.inf
    # Also handle cases where a different logit than the winner has the smallest mean change.
    excluded = mu.copy()
    excluded[idx, winner] = np.inf
    return dict(mean_max=np.ptp(mu, axis=1), mean_winner=mu[idx, winner]-excluded.min(1),
                student_max=avg_ratio.max(axis=(1, 2)), student_winner=avg_ratio[idx, winner].max(1))


def with_controls(tag):
    a = read_scores(tag, K)
    r = load(tag, K)
    extra = data.read_pack(OUT/"mechanism"/(tag+".npz"), dict(tag=tag, base=data.digest(score_file(tag, K))))
    a.update({key:extra[key] for key in C["exclude_extremes"]})
    a.update(magnitudes(r["z"], r["delta"]))
    return a


def prefixes(tag, model, normal):
    x, ix = select_images(tag, normal)
    r = load(tag, K)
    require(np.array_equal(r["index"], ix), tag)
    u, d = predict(model, x, r["coords"])
    outputs = {}
    for k in C["counts"]:
        require(K % k == 0, "whole blocks")
        for j in range(0, K, k):
            sl = slice(j, j+k)
            b = score_batch(r["z"], r["delta"][:, sl], u[:, sl], d[:, sl],
                            Q["min_logit_diff"], np.random.default_rng(Q["shuffle_seed"]).permutation(k))
            for m in C["primary_cases"]:
                outputs[f"{m}_{k}_{j}"] = b[m]
                if j == 0 and k in Q["counts"]:
                    np.testing.assert_allclose(b[m], read_scores(tag, k)[m], rtol=2e-6, atol=1e-6)
    data.store_pack(OUT/"counts"/(tag+".npz"), outputs, dict(tag=tag, base=data.digest(score_file(tag, K))))
    print("count diagnostics", tag, flush=True)


def count_table(items):
    bank = {tag: data.read_pack(OUT/"counts"/(tag+".npz"), dict(tag=tag, base=data.digest(score_file(tag, K))))
            for tag in Q["priority"]}
    rows = []
    for name in C["primary_cases"]:
        for k in C["counts"]:
            for j in range(0, K, k):
                m = f"{name}_{k}_{j}"
                threshold = thresholds(bank["calibration"], m)[0]
                n = bank["normal"][m]
                for tag in TAGS:
                    v = bank[tag][m][items[tag]["success"]]
                    rows.append(dict(tag=tag, method=name, k=k, offset=j, n=len(v), auc=auc(v,n),
                                     tpr=(v > threshold).mean(), fpr=(n > threshold).mean()))
    df = save_table("pairs", rows)
    cols = ["method", "k", "offset"]
    total = df.groupby(cols)[["tpr", "auc", "fpr"]].mean()
    by_tag = df.pivot(index=cols, columns="tag", values="tpr")
    g = total.join(by_tag).groupby(level=[0, 1])
    agg = g.mean()
    agg["min_tpr"], agg["max_tpr"] = g.min().tpr, g.max().tpr
    save_table("pair_counts", agg.reset_index())
    print(agg.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    setup()
    if args.report:
        items = {t: with_controls(t) for t in Q["priority"]}
        keys = C["primary_cases"]+C["margin_controls"]+C["exclude_extremes"]
        summarize(items, keys, "mechanism")
        count_table(items)
    else:
        model = trained()
        x = data.clean("normal")
        for tag in args.tags or Q["priority"]:
            prefixes(tag, model, x)
