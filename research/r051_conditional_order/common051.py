"""Verified read-only data access and a scene-balanced screen for r051."""
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text("utf-8"))
OUT = ROOT / P["output"]
sys.path.insert(0, str(ROOT / P["reader"]))
from base048 import data, require, MODEL, TAGS, DEV, classifier, inputs, prior
from confirm048 import load_result

for filename, sha in P["reader_sha256"].items():
    data.checked(ROOT / P["reader"] / filename, sha)
require(MODEL == P["model"] and P["weight"] == prior.P["weight_sha256"], "model")
require(len({P[k+"_fold"] for k in ("screen", "calibration", "held")}) == 3, "split")
Q, T, E = (P[k] for k in ("probe", "train", "evaluate"))
OUT.mkdir(exist_ok=True, parents=True)


def hashes(*names):
    return {k: data.digest(HERE / k) for k in ("protocol.yaml", "common051.py", *names)}


def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def representatives(scene, eligible, seed):
    rng = np.random.default_rng(seed)
    return np.asarray([rng.choice(np.flatnonzero(eligible & (scene == s)))
                       for s in np.unique(scene[eligible])])


def panel():
    clean = data.subset(MODEL, "normal")
    valid = clean["fold"] == P["screen_fold"]
    eligible = valid.copy()
    for tag in TAGS:
        a = data.subset(MODEL, tag)
        eligible &= np.isin(clean["ids"], a["ids"])
    screen = representatives(clean["scene"], eligible, P["scene_seed"])
    cal = np.flatnonzero(clean["fold"] == P["calibration_fold"])
    require(np.array_equal(clean["ids"], np.arange(len(clean["ids"]))), "normal ordering")
    require(len(screen) == len(np.unique(clean["scene"][valid])) == P["n_screen"], "panel size")
    require(len(cal) == P["n_calibration"] and
            not set(clean["scene"][screen]) & set(clean["scene"][cal]), "calibration")
    return screen, cal


def selection(tag):
    screen, cal = panel()
    if tag == "calibration":
        return "normal", cal
    a = load_result(tag)
    if tag == "external":
        eligible = a["fold"] == P["screen_fold"]
        return tag, representatives(a["scene"], eligible, P["scene_seed"])
    index = {int(k): j for j, k in enumerate(a["ids"])}
    require(len(index) == len(a["ids"]), tag)
    idx = np.array([index[k] for k in screen])
    require((a["fold"][idx] == P["screen_fold"]).all(), tag)
    return tag, idx


def select_images(tag, normal):
    role, idx = selection(tag)
    images, ctx = inputs(role, normal)
    prior_scores = load_result(role)
    for k in ("ids", "fold", "scene", "label"):
        require(np.array_equal(prior_scores[k], ctx[k]), (tag, k))
    x = np.ascontiguousarray(images[idx])
    require(np.isfinite(x).all() and x.dtype == np.float32 and 0 <= x.min() <= x.max() <= 1, tag)
    return x, idx


def save_table(name, rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8")
    return df
