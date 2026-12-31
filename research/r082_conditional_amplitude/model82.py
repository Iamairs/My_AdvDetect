"""Normal-only conditional linear predictor. All scores use one observation at a time."""
import hashlib
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
A, S = P["predictor"], P["sampling"]
for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = str(A["threads"])
for filename, sha in P["bind"].items():
    if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != sha:
        raise ValueError(filename)

import numpy as np
from scipy.linalg import solve_triangular

sys.path[:0] = [str(ROOT / "research" / d) for d in
                ("r080_channel_groups", "r057_masked_feature_prediction")]
import common80 as archive
from common80 import check, digest, read, write


def signature():
    return {file: digest(HERE / file) for file in ("model82.py", "fit82.py", "protocol.yaml")}


def reader():
    from base057 import Local, P as protocol, INFO
    for path, sha in protocol["bind"].items():
        check(digest(ROOT / path) == sha, path)
    check(INFO["weight"] == archive.P["weight_sha"] and
          INFO["digest"] == archive.P["manifest_sha"], "model or dataset")
    return Local()


def blocks(images):
    check(images.shape[1:] == (1, 128, 128) and images.dtype == np.float32, "input")
    check(np.isfinite(images).all() and images.min() >= 0 and images.max() <= 1, "range")
    b, d = A["block"], A["side"]
    n = 128 // b
    left = (n - d) // 2
    pooled = images[:, 0].reshape(len(images), n, b, n, b).mean((2, 4))
    return pooled[:, left:left+d, left:left+d].reshape(len(images), -1).astype(np.float64)


def pack_pixels(tag, images, pack, inv):
    meta = inv["groups"][tag]
    check(len(images) == len(pack["pred"]), tag)
    check(hashlib.sha256(np.ascontiguousarray(images)).hexdigest() == meta["pixels"], tag)
    return blocks(images)


def whiten(x, par):
    return ((x.astype(np.float64) - par["mu"]) / par["sd"]) @ par["chol"]


def directions(x, par):
    z = whiten(x, par)
    length = np.linalg.norm(z, axis=1, keepdims=True)
    check((length > 0).all(), "zero vector")
    return z / length


def squared(x):
    return np.square(x).sum(axis=1)


def triangular_weights(x, dim, ridge):
    """Each column is the residual on one block using earlier columns only."""
    gram = x.T @ x + ridge * np.eye(x.shape[1])
    chol = np.linalg.cholesky(gram)
    w = solve_triangular(chol.T, np.diag(chol.diagonal()), lower=False)
    check(not np.any(np.tril(w, -1)), "future block leakage")
    np.testing.assert_allclose(w.diagonal(), 1., atol=1e-12)
    return w[:, -dim:]


def fit(b, rows):
    mu, sd, means, inv = archive.md_fit(rows["signed"], rows["label"])
    par = dict(mu=mu, sd=sd, means=means, inv=inv, chol=np.linalg.cholesky(inv),
               center=b.mean(0), scale=np.sqrt(squared(b).mean()))
    y = (b - par["center"]) / par["scale"]
    z = directions(rows["signed"], par)
    par["offset"] = z.mean(0)
    z -= par["offset"]
    # Each observation has two equal-weight contexts; the past-block slopes are tied.
    w = A["present_weight"]
    design = np.vstack([np.c_[z, y] * np.sqrt(w), np.c_[np.zeros_like(z), y] * np.sqrt(1-w)])
    weights = triangular_weights(design, y.shape[1], A["ridge"])
    par.update(past=weights[z.shape[1]:], feature=weights[:z.shape[1]])
    return par


def residuals(b, signed, par):
    y = (b - par["center"]) / par["scale"]
    z = directions(signed, par) - par["offset"]
    e0 = y @ par["past"]
    return e0, z @ par["feature"]


def score(b, rows, par):
    h = rows["signed"].astype(np.float64)
    e0, dz = residuals(b, h, par)
    null, full = squared(e0), squared(e0 + dz)
    delta = full - null
    np.testing.assert_allclose(delta, (dz * (2*e0 + dz)).sum(1), atol=1e-10)
    diff = (h - par["mu"]) / par["sd"] - par["means"][rows["pred"]]
    md = ((diff @ par["inv"]) * diff).sum(1)
    check(P["scores"] == ["difference", "with_feature", "without_feature", "md_signed"], "order")
    values = np.column_stack([delta, full, null, md])
    check(np.isfinite(values).all(), "nonfinite scores")
    return values


def indices(scores, fpr):
    """Largest attainable TPR at or below the empirical FPR budget with strict >."""
    return np.sort(scores, axis=0)[-1 - int(np.floor(len(scores) * fpr))]


def calibrate(x):
    rank = int(np.ceil((len(x) + 1) * (1 - S["alpha"])))
    return np.sort(x, axis=0)[rank-1]


def locked():
    lock = read(OUT / "lock.json")
    check(lock["code"] == signature() and lock["scores"] == P["scores"], "fit changed")
    for name, sha in lock["files"].items():
        check(digest(OUT / name) == sha, name)
    with np.load(OUT / "predictor.npz", allow_pickle=False) as saved:
        par = dict(saved)
    with np.load(OUT / "source_scores.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(calibrate(saved["cal17"]), par["cut"])
    return par
