"""Shared read-only assets of the third-round frozen detector."""

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / "protocol.yaml"
CFG = yaml.safe_load(CONFIG.read_text("utf8"))
OUT = ROOT / CFG["output"]
ARCHIVE = ROOT / CFG["archive"]
AUDIT = ARCHIVE / "audit/normal_only"
CACHE = ARCHIVE / "build/clean3"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text("utf8"))


def require(ok, key):
    if not ok:
        raise ValueError(f"Verification failed: {key}")


require(sha(AUDIT / "frozen.json") == CFG["freeze_hash"], "freeze")
PLAN = read_json(AUDIT / "frozen.json")


def load(model):
    cfg = PLAN["models"][model]
    files = []
    for tag, field in [("normal", "data_hash"), ("frozen", "file_hash"), ("evaluation", None)]:
        path = CACHE / f"{model}_{tag}.npz"
        if field:
            require(sha(path) == cfg[field], path)
        files.append(dict(np.load(path)))
    require(str(files[-1]["freeze"]) == CFG["freeze_hash"], model)
    return files
