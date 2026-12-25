"""No labels, comparison images or clean counterparts enter score_batch."""
import argparse
import hashlib
import numpy as np
from scipy.special import expit, softmax

from common051 import (Q, E, OUT, TAGS, data, setup, require, load_result, select_images,
                       save_table, hashes)
from order051 import predict, trained, FILE, calibration
from capture051 import load, path, coordinates

METHODS = [E["primary"], *E["directional"], *E["controls"]]
SOURCE = hashes("capture051.py", "order051.py", "scores051.py")


def aggregate(total, left, right, z, name):
    n, c = z.shape
    matrix = np.zeros((n, c, c), dtype=float)
    matrix[:, left, right] = total
    matrix[:, right, left] = -total
    win, second = np.argsort(-z, axis=1, kind="stable")[:, :2].T
    row = matrix[np.arange(n), win].copy()
    row[np.arange(n), win] = -np.inf
    return {name+"_max": np.max(abs(total), axis=1),
            name+"_top2": matrix[np.arange(n), win, second],
            name+"_winner": np.max(row, axis=1)}


def score_batch(z, delta, logits, diff, tolerance, permutation):
    # delta is original minus swapped for every class, NOT the change in top-1 probability.
    n, k, c = delta.shape
    left, right = np.triu_indices(c, 1)
    tested = np.sign(diff)
    actual = logits.astype(float)*tested
    residual = tested*expit(-actual)  # I[first is brighter] - P[first is brighter]
    margins = delta[:, :, left] - delta[:, :, right]
    sign = np.sign(margins) * (np.abs(margins) > tolerance)
    pref = sign * tested[:, :, None]  # +1 if the larger value at first favors the first class
    scale = np.sqrt(k)
    def total(value):
        return np.einsum("nkh,nk->nh", pref, value, dtype=float)/scale
    corrected = total(residual)
    raw = total(0.5 * tested)
    shuffled = total(residual[:, permutation])
    out = aggregate(corrected, left, right, z, "corrected")
    out.update(aggregate(raw, left, right, z, "raw"))
    win, second = np.argsort(-z, axis=1, kind="stable")[:, :2].T
    i = np.arange(n)
    drop = delta[i, :, win] - delta[i, :, second]
    valid = tested != 0
    losses = np.where(valid, np.logaddexp(0, -actual), 0)
    out.update(shuffled_max=np.abs(shuffled).max(1),
               surprise=losses.sum(1)/np.maximum(valid.sum(1), 1),
               pref_abs=np.mean(abs(drop), axis=1), drop=np.mean(drop, axis=1),
               spread=np.std(drop, axis=1), gap=z[i, second]-z[i, win],
               pred=win, runner=second, confidence=softmax(z.astype(float), axis=1)[i, win],
               equal_rate=np.mean(~valid, axis=1), weak_rate=np.mean(abs(drop) <= tolerance, axis=1),
               active=(valid & (abs(drop) > tolerance)).sum(1),
               positive=(valid & (drop > tolerance)).sum(1))
    return out


def score_file(tag, k):
    return OUT / ("scores_"+str(k)) / (tag + ".npz")


def binding(tag, k, source_count):
    response_file = path(tag, source_count)
    return dict(tag=tag, k=k, source=SOURCE, model_sha=data.digest(FILE),
                response_sha=data.read(response_file.with_suffix(".json"))["sha256"])


def read_scores(tag, k, source_count=None):
    if source_count is None:
        source_count = max(Q["counts"])
    return data.read_pack(score_file(tag, k), binding(tag, k, source_count))


def compute(tag, model, clean, source_count, counts):
    record = load(tag, source_count)
    coords, z, delta = (record[k] for k in ("coords", "z", "delta"))
    x, idx = select_images(tag, clean)
    require(np.array_equal(idx, record["index"]) and
            np.array_equal(coords, coordinates(source_count)), tag+" selection")
    meta = data.read(path(tag, source_count).with_suffix(".json"))
    require(hashlib.sha256(x).hexdigest() == meta["images"], tag+" pixels")
    role = "normal" if tag == "calibration" else tag
    old = load_result(role)
    # The matching order model sees a single chip and the unordered pair, never the response.
    logits, diffs = predict(model, x, coords)
    for k in counts:
        require(k <= source_count, "count")
        perm = np.random.default_rng(Q["shuffle_seed"]).permutation(k)
        out = score_batch(z, delta[:, :k], logits[:, :k], diffs[:, :k], Q["min_logit_diff"], perm)
        out.update(black=(x == 0).sum(axis=(1, 2, 3)))
        for key in ("ids", "fold", "scene", "label", "success", "a_pos_pred", "b_raw_pred", "pred"):
            out["historical_pred" if key == "pred" else key] = old[key][idx]
        if tag in TAGS:
            require(np.all(~out["success"] | (out["label"] != out["historical_pred"])), tag)
        require(all(np.isfinite(out[m]).all() for m in METHODS), "scores")
        stats, bins = calibration(logits[:, :k], diffs[:, :k])
        data.store_pack(score_file(tag, k), out, dict(binding(tag, k, source_count),
                         order=stats, reliability=bins, prediction_changes=meta["changed"]))
        print(tag, k, "n", len(z), "loss", round(stats["loss"], 5),
              "mean max/top2", *[round(out[m].mean(), 3) for m in
                                  ("corrected_max", "corrected_top2", "raw_max", "raw_top2")],
              "ties", round(out["equal_rate"].mean(), 4), flush=True)


def run(tags):
    setup()
    model = trained()
    clean = data.clean("normal")
    for tag in tags:
        compute(tag, model, clean, max(Q["counts"]), Q["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    run(args.tags or Q["priority"])
