"""Frozen MSTAR representations and single-image channel group measurements."""
import hashlib
import json
import math
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
CFG = P["train"]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(CFG["threads"])

import numpy as np

OUT = ROOT / P["output"]
ARCHIVE = ROOT / P["archive"]
K, D, C = P["groups"], P["channels"], P["classes"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def signature():
    return {name: digest(HERE / name) for name in ("protocol.yaml", "common80.py", "fit80.py")}


def inventory():
    path = ARCHIVE / "inventory.json"
    check(digest(path) == P["inventory_sha"], "archive inventory")
    rec = read(path)
    meta = rec["inputs"]
    check(meta["model"] == P["model"] and meta["weight"] == P["weight_sha"], "model")
    check(meta["digest"] == P["manifest_sha"] == digest(ROOT / P["manifest"]), "data")
    for name, sha in rec["version"].items():
        check(digest(HERE.parent / "r058_context_prediction" / name) == sha, name)
    return rec


def load(tag, inv, *, evaluation=False):
    if not evaluation:
        check(tag in ("fit", "dev", "cal17", "head"), "non-training input")
    path = ARCHIVE / "frozen" / (tag + ".npz")
    meta = read(path.with_suffix(".json"))
    check(meta["version"] == inv["version"] and meta["tag"] == tag, tag)
    check(meta["classifier"] == P["weight_sha"] and meta["dataset"] == P["manifest_sha"], tag)
    if tag != "head":
        check(all(inv["groups"][tag][k] == val for k, val in meta.items()), tag)
    expected = P["head_sha"] if tag == "head" else inv["groups"][tag]["sha256"]
    check(digest(path) == expected == meta["sha256"], tag)
    with np.load(path, allow_pickle=False) as a:
        return {n: a[n] for n in a.files if n not in ("c1", "c2", "c3", "early")}


def validate(pack, head):
    x = pack["deep"].astype(np.float64)
    z = x @ head["weight"].astype(np.float64).T + head["bias"]
    check(x.shape == (len(z), D) and z.shape[1] == C and np.all(x >= 0), "features")
    np.testing.assert_allclose(pack["z"], z, atol=1e-4, rtol=1e-5)
    np.testing.assert_array_equal(pack["z"].argmax(1), pack["pred"])
    return float(np.max(np.abs(z - pack["z"])))


def matrix(groups):
    check(groups.shape == (D,), "partition shape")
    np.testing.assert_array_equal(np.bincount(groups, minlength=K), np.full(K, D // K))
    return np.eye(K)[groups].T


def center(v):
    return v - v.mean(-1, keepdims=True)


def measurements(x, head):
    # The common bias cancels in every difference. Work with centered columns of W.
    x = np.asarray(x, dtype=np.float64)
    w = center(head["weight"].astype(np.float64).T)
    full = x @ w
    e = (K - 1) * (D * (x**2 @ (w**2).sum(1)) - (full**2).sum(1)) / (D - 1)
    check(e.min() > 0, "zero random partition expectation")
    return x, w, full, e


def difference(parts, groups):
    x, w, full, e = parts
    mask = matrix(groups)
    scores = np.stack([(x * row) @ w * K for row in mask])
    np.testing.assert_allclose(scores.mean(0), full, atol=1e-9)
    raw = np.square(scores - full).sum(2).mean(0)
    return raw / e, raw


def upper(scores):
    n = math.ceil(len(scores) * CFG["top_fraction"])
    return float(np.partition(scores, -n)[-n:].mean())


def md_fit(x, labels):
    x = x.astype(np.float64)
    mu = x.mean(0)
    std = x.std(0, ddof=1)
    std[std < 1e-10] = 1.0
    a = (x - mu) / std
    means = np.stack([a[labels == j].mean(0) for j in range(C)])
    res = a - means[labels]
    cov = res.T @ res / (len(a) - C) + P["md_ridge"] * np.eye(D)
    return mu, std, means, np.linalg.inv(cov)


def score(pack, params):
    parts = measurements(pack["deep"], params)
    out = {}
    for seed in P["seeds"]:
        for method in ("learned", "random"):
            key = f"{method}_{seed}"
            scaled, raw = difference(parts, params[key])
            out[key] = scaled
            if method == "learned":
                out[f"unscaled_{seed}"] = raw
    out["class_means"] = difference(parts, params["class_means"])[0]
    out["energy"] = np.square(parts[0]).sum(1)
    out["random_expected"] = parts[3]
    ordered = np.sort(pack["z"].astype(np.float64), axis=1)
    out["margin"] = ordered[:, -2] - ordered[:, -1]
    for key in ("deep", "signed"):
        mu, sd, means, inv = (params[key + "_" + k] for k in ("mu", "sd", "means", "inv"))
        dx = (pack[key] - mu) / sd - means[pack["pred"]]
        out["md_" + key] = ((dx @ inv) * dx).sum(1)
    vals = np.stack(list(out.values()), 1)
    check(np.isfinite(vals).all(), "nonfinite scores")
    return list(out), vals


def calibrate(x):
    rank = math.ceil((len(x) + 1) * (1 - P["alpha"]))
    return np.sort(x, axis=0)[rank - 1]
