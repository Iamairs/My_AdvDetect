"""Join exported scores by role, model, method and scene. No image inference here."""

import argparse
import numpy as np
import pandas as pd
import yaml

from settings import HERE, DEST, MODELS, OPT, TAGS, read_json, require, sha, role_file

EXTRA = yaml.safe_load((HERE / "additional.yaml").read_text("utf8"))
FOLLOWUP = yaml.safe_load((HERE / "followup.yaml").read_text("utf8"))
CONTROL = yaml.safe_load((HERE / "controls.yaml").read_text("utf8"))["report"]
GROUPS = {"all": TAGS, "six": TAGS[:6], "four": TAGS[:3], "eight": TAGS[3:6], "l2": TAGS[6:]}


def selection():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    chosen = parser.parse_args().models or MODELS
    require(set(chosen) <= set(MODELS), "model selection")
    return chosen


def read(name, filename, methods=None):
    with np.load(DEST / name / (filename + ".npz"), allow_pickle=False) as pack:
        return {k: pack[k] for k in (pack.files if methods is None else methods)}


def save(frame, filename, *, model=None):
    folder = DEST if model is None else DEST / model
    frame = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    frame.to_csv(folder / (filename + ".csv"), index=False, encoding="utf-8-sig")
    return frame


def joined(filename):
    return pd.concat(
        [
            pd.read_csv(DEST / name / (filename + ".csv"), encoding="utf-8-sig").assign(model=name)
            for name in MODELS
        ],
        ignore_index=True,
    )


def check_run(name):
    meta = read_json(DEST / name / "audit.json")
    for path, digest in meta["code"].items():
        require(sha(HERE / path) == digest, (name, path))
    for role in ["normal", *TAGS, "external"]:
        require(meta["inputs"][role] == sha(role_file(name, role)), (name, role))


def layout(context):
    return {
        k: np.flatnonzero(context["role"] == k) for k in dict.fromkeys(context["role"].tolist())
    }


def paired(a, b):
    """Report gains of b against a and the corresponding number lost."""
    require(a.dtype == b.dtype == bool and a.shape == b.shape, "boolean pair")
    return dict(
        n=len(a),
        before=int(a.sum()),
        after=int(b.sum()),
        both=int((a & b).sum()),
        gained=int((~a & b).sum()),
        lost=int((a & ~b).sum()),
        neither=int((~a & ~b).sum()),
        before_rate=100 * a.mean() if len(a) else np.nan,
        after_rate=100 * b.mean() if len(a) else np.nan,
        delta=100 * (b.mean() - a.mean()) if len(a) else np.nan,
    )


def percentage(x):
    return float(100 * np.mean(x)) if len(x) else np.nan
