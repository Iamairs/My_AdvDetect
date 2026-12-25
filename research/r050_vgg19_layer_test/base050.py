"""Bind VGG19 scores to r048's scene split, operating points and data reader."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT / Q["reference"]))
from base048 import (data, require, P, TAGS, ORDINARY, ordinary, q8, tensor, to_numpy,
                     arrays, blocks, prior)
from confirm048 import Q as SETTINGS, load_result as resnet_score
from common import SUP

MODEL = Q["model"]
OUT = ROOT / Q["output"]
GROUPS = yaml.safe_load((ROOT / Q["groups"]).read_text(encoding="utf-8"))["conditions"]
PROTOCOLS = {k: SETTINGS["protocols"][k] for k in Q["protocols"]}
MAIN = PROTOCOLS["confirm"]
LAYERS = Q["primary"] + Q["secondary"]
KEYS = [*LAYERS, *Q["baselines"], *(k+"_near" for k in LAYERS)]
CORE = ["normal", *TAGS]
ROLES = [*CORE, "external", "cal17", *ORDINARY, *("q8_"+k for k in TAGS)]

for path, sha in Q["checks"].items():
    data.checked(ROOT / path, sha)
data.checked(SUP, Q["supplement_sha256"])
require(Q["batch"] == P["batch"] and Q["ridge"] == P["ridge"] and
        Q["floor"] == P["probe"]["floor"], "mismatched baseline settings")
require(list(Q["targets"]) == LAYERS and [*GROUPS["linf"], *GROUPS["l2"]] == TAGS, "groups")
OUT.mkdir(exist_ok=True, parents=True)


def sources(*paths):
    return {k: data.digest(HERE / k) for k in ("protocol.yaml", "base050.py", "capture050.py", *paths)}


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (name+".csv"), encoding="utf-8", index=False)
    return df


def meta(tag):
    return dict(source=sources(), tag=tag, weight=Q["weight_sha256"], model=MODEL)


def load(tag):
    return data.read_pack(OUT / "scores" / (tag+".npz"), meta(tag))


def inputs(tag, normal):
    if tag in (Q["fit"], "cal17"):
        return data.clean(tag), dict(label=data.labels(tag),
               scene=np.array([r["parent_scene"] for r in data.records()[tag]]))
    if tag == "external":
        return data.external(), dict(data.subset(MODEL, tag),
               serial=np.array([r["serial"] for r in data.external_records()]))
    if tag in ORDINARY:
        return ordinary(normal, tag), data.subset(MODEL, "normal")
    if tag == "normal":
        return normal, data.subset(MODEL, tag)
    key = tag.removeprefix("q8_")
    x = data.cached(MODEL, key, normal)
    return (x if key == tag else q8(x)), data.subset(MODEL, key)


def check_data():
    cfg, bind = data.inventory(MODEL)
    require(bind["checkpoint_sha256"] == Q["weight_sha256"], "checkpoint")
    base = data.subset(MODEL, "normal")
    require(np.bincount(base["fold"]).tolist() == SETTINGS["normal_counts"], "counts")
    fit = data.records()[Q["fit"]]
    require(len(fit) == Q["n_fit"] and not {s["parent_scene"] for s in fit} &
            set(base["scene"]), "fit/test overlap")
    for tag, n, total in zip(TAGS,Q["confirm_success"],Q["success"],strict=True):
        a = data.subset(MODEL,tag)
        i, ok = a["ids"], a["success"]
        require(np.array_equal(a["fold"],base["fold"][i]), "fold alignment")
        require(ok.sum() == total and ok[np.isin(a["fold"],list(MAIN))].sum() == n, tag)
        require(np.all(~ok | ((base["pred"][i] == a["label"]) & (a["pred"] != a["label"]))), tag)
    return cfg, bind
