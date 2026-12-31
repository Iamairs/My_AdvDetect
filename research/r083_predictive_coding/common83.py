"""Frozen MSTAR inputs, normal-only fitting boundary, and shared helpers."""
import csv
import hashlib
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
TRAIN, C = P["train"], P["inference"]
for name, sha in P["bind"].items():
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha:
        raise ValueError(name)
sys.path.insert(0, str(HERE.parent / "r082_conditional_amplitude"))
import model82 as old
from model82 import archive, check, digest, read, write, np, calibrate, indices

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = str(TRAIN["threads"])

import torch
from torch import nn

torch.set_num_threads(TRAIN["threads"])
S = old.S
SOURCE = ("fit", "dev", "cal17")
RANDOM = ["random_" + str(s) for s in C["random_seeds"]]
BRANCHES = ["free", "decision", "pca"] + RANDOM


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signature(*extras):
    files = ("protocol.yaml", "common83.py", "fit83.py", *extras)
    return {file: digest(HERE / file) for file in files}


def archived(tag, inv, head, *, evaluation=False):
    pack = archive.load(tag, inv, evaluation=evaluation)
    with np.load(archive.ARCHIVE / "frozen" / (tag + ".npz"), allow_pickle=False) as f:
        pack["c3"] = f["c3"]
    archive.validate(pack, head)
    check(pack["c3"].shape == (len(pack["deep"]), 256), "Layer3")
    check(np.isfinite(pack["c3"]).all(), "non-finite")
    return pack


def normal_sets():
    inv = archive.inventory()
    head = archive.load("head", inv)
    seen, sets = set(), {}
    for tag in SOURCE:
        x = archived(tag, inv, head)
        check(len(x["label"]) == S[tag] and not seen.intersection(x["scene"]), tag)
        seen.update(x["scene"])
        sets[tag] = x
    return sets, head, sorted(seen)


def standardized(pack, par):
    return tuple((pack[key].astype(np.float64) - par[key + "_mean"]) / par[key + "_sd"]
                 for key in ("deep", "c3"))


def centered_weights(w, sd):
    # With x in standardized coordinates, changing x by u changes centered logits by u @ B.
    return (w - w.mean(0)).T * sd[:, None]


def projector_basis(b):
    u, sv, _ = np.linalg.svd(b, full_matrices=False)
    r = b.shape[1] - 1
    check(sv[r] < 1e-10 and sv[r-1] > 1e-6, "unexpected centered head rank")
    return u[:, :r]


def decoder():
    return nn.Sequential(nn.Linear(512, TRAIN["hidden"]), nn.SiLU(), nn.Linear(TRAIN["hidden"], 256))


def trained():
    info = read(OUT / "fit.json")
    check(info["code"] == signature(), "fit code")
    for path, sha in info["files"].items():
        check(digest(OUT / path) == sha, path)
    net = decoder()
    net.load_state_dict(torch.load(OUT / "decoder.pt", map_location="cpu", weights_only=True))
    with np.load(OUT / "params.npz", allow_pickle=False) as f:
        return net.eval().requires_grad_(False).double(), dict(f), info
