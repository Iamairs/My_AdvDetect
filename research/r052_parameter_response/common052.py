"""Frozen MSTAR reader. Keep all experimental choices and outputs under r052."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
K, F, E, R = (P[k] for k in ("kernel", "finite", "evaluate", "runtime"))
OUT = ROOT / P["output"]
sys.path.insert(0, str(ROOT / P["reader"]))
import common051 as old
from common051 import data, classifier, DEV, require, TAGS, MODEL, load_result
from held051 import held_indices, ROLES as HELD_ROLES
from held_report051 import read as read_held
from scores051 import read_scores

for file, sha in P["reader_hashes"].items():
    data.checked(ROOT / P["reader"] / file, sha)
require(P["model"] == MODEL and old.P["weight"] == P["weight"], "classifier")
require(P["screens"]["calibration"] == old.P["n_calibration"], "calibration")
D = sum(K["channels"])
OUT.mkdir(exist_ok=True, parents=True)


def setup():
    old.setup()
    torch.set_num_threads(R["cpu_threads"])
    data.P["thermal"] = R["thermal"].copy()


def signatures(*files):
    return {f:data.digest(HERE/f) for f in ("protocol.yaml","common052.py",*files)}


def table(name, records):
    path = OUT / (name + ".csv")
    path.parent.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(records)
    frame.to_csv(path, encoding="utf-8", index=False)
    return frame


def filename(split, tag):
    return OUT / "scores" / split / (tag+".npz")


def source(tag):
    require(tag in P["source"], "source")
    x, y = data.clean(tag), data.labels(tag)
    scene = np.array([r["parent_scene"] for r in data.records()[tag]])
    require(len(y) == len(x) == P["source"][tag], tag)
    require(not {r["parent_scene"] for r in data.records()["fit"]} &
            {r["parent_scene"] for r in data.records()["dev"]}, "source scenes")
    return x, y, scene


def reference(split, t):
    if split == "held":
        return read_held(t)
    if split == "screen":
        return read_scores(t, max(old.Q["counts"]))
    if split == "calibration" and t == "normal":
        return read_scores("calibration", max(old.Q["counts"]))
    raise ValueError((split,t))


class Dataset:
    def __init__(self, split):
        self.split = split
        self.normal = data.clean("normal")
        self.indices = held_indices() if split=="held" else None

    def get(self, t):
        role = "calibration" if self.split=="calibration" else t
        if self.indices is None:
            raw, ix = old.selection(role)
        else:
            raw, ix = t, self.indices[t.removeprefix("q8_")]
        ref = load_result(raw)
        x, ctx = old.inputs(raw, self.normal)
        fields = ("ids","fold","label","scene","success")
        for k in fields:
            require(np.array_equal(ctx[k][ix], ref[k][ix]), (role,k))
        batch = np.ascontiguousarray(x[ix])
        require(np.isfinite(batch).all() and batch.dtype==np.float32 and
                0<=batch.min()<=batch.max()<=1, "input range")
        info = {k:ref[k][ix] for k in (*fields,"a_pos_pred","b_raw_pred","ordered")}
        info["historical_pred"] = ref["pred"][ix]
        if t=="external":
            info["serial"] = ref["serial"][ix]
        if self.split!="held" or t in HELD_ROLES:
            prior = reference(self.split,t)
            for k in fields:
                require(np.array_equal(info[k],prior[k]),(t,"r051",k))
            info["vote"] = prior["corrected_max"]
        if t!="external":
            require(len(ix) == P["screens"][self.split], (t, len(ix)))
        return batch, info


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
