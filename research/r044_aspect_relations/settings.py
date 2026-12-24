"""Local read-only dependencies and run identity for r044."""
from pathlib import Path
import json
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / "protocol.yaml"
OPT = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
DEST = ROOT / OPT["output"]
REF = ROOT / OPT["reference_report"]
PRIOR = ROOT / OPT["prior"]
sys.path.insert(0, str(PRIOR))

from common import CFG, DATA, MODELS, OUT, P, PLAN, SUP, BIND, read_json, require, sha, split
from orbit import CENTERS, OFFSETS, SITES

TAGS = OPT["conditions"]
LEVELS = OPT["curvature"]["levels"]
require(MODELS == OPT["models"], "model order")
require(TAGS == P["primary"] + P["secondary"] + P["supplementary"], "attack order")
require(OPT["batch"] == P["batch"] and OPT["fpr"] == CFG["alpha"], "reference protocol")
require(OPT["seed"] == CFG["seed"] and OPT["folds"] == CFG["folds"] == 3, "splits")
require(OPT["centers"] == [list(t) for t in CENTERS] and len(SITES) == 13, "site layout")


def checked(path):
    require(sha(path) == OPT["digests"][path.name], path)
    return path


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")


def bound_pack(path):
    meta = read_json(path.with_suffix(".json"))
    require(meta["sha256"] == sha(path), path)
    with np.load(path, allow_pickle=False) as pack:
        return dict(pack)


def ext_records():
    return read_json(checked(OUT / "unseen_serials.json"))


def capture_identity(name):
    files = [
        CONFIG, HERE / "extract.py", HERE / "settings.py", HERE / "curvature.py",
        PRIOR / "protocol.yaml", PRIOR / "prepare.py", PRIOR / "stress_inputs.py",
        PRIOR / "orbit.py", PRIOR / "orbit.yaml", PRIOR / "common.py",
        ROOT / "research/r024_csrd_model_discovery/discover.py",
        ROOT / CFG["original_config"], OUT / f"{name}_scores.json",
        OUT / f"{name}_external_features.json",
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def role_file(name, tag):
    return DEST / "observations" / name / (tag + ".npz")
