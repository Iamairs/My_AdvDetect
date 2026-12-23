"""Read a checksum-bound r040 snapshot without modifying the earlier experiments."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / "protocol.yaml"
P = yaml.safe_load(CONFIG.read_text("utf8"))
OUT = ROOT / P["output"]
SRC = ROOT / P["source"]
sys.path.insert(1, str(SRC.parent))
from assets import CFG, CACHE, PLAN, load, require, sha, read_json, OUT as OLD
from score import split, threshold
from geometry import circular, locals_for_grid

require(SRC == SRC.parent / "protocol.yaml", "source")
require(sha(OLD / "checks.json") == P["source_checks"], "r040 checks")
CHECKS = read_json(OLD / "checks.json")
for module in [SRC, SRC.parent / "assets.py", SRC.parent / "score.py", SRC.parent / "geometry.py"]:
    require(CHECKS[module.name] == sha(module), module)
SUP = ROOT / P["supplement"]
require(sha(SUP) == P["supplement_hash"], "supplement checks")
BIND = read_json(SUP)
TOKEN = hashlib.sha256(
    json.dumps(BIND, sort_keys=True, ensure_ascii=False).encode("utf8")
).hexdigest()
DATA = ROOT / CFG["data"]
MODELS = list(PLAN["models"])
S = P["support"]
D = P["directions"]
EPS = S["eps"]


def verified(name):
    for p in [
        CACHE / f"{name}_evaluation.npz",
        OLD / f"{name}_features.npz",
        OLD / f"{name}_scores.npz",
    ]:
        require(sha(p) == CHECKS[p.name], p)
    src, bank, ev = load(name)
    keep = ~np.isin(src["train_scene"], src["cal_scene"])
    require(np.array_equal(bank["az"], src["train_angle"][keep]), "train angles")
    require(not np.intersect1d(src["train_scene"], ev["scene"]).size, "scene overlap")
    old = dict(np.load(OLD / f"{name}_features.npz"))
    require(str(old["freeze"]) == CFG["freeze_hash"], "old feature binding")
    require(P["roles"] == list(ev["roles"]) + P["supplementary"], "conditions")
    return src, bank, ev, keep, old


def layout(ev):
    # Flat sequence of all outputs. Each row keeps its original image index.
    n = len(ev["label"])
    idx = [np.arange(n) for _ in ev["roles"]] + [np.array(BIND["ids"]) for _ in P["supplementary"]]
    cuts = np.cumsum([0] + list(map(len, idx)))
    return np.concatenate(idx), {r: slice(i, j) for r, i, j in zip(P["roles"], cuts, cuts[1:])}


def weights_from_distance(x):
    x = x - x.min(axis=1, keepdims=True)
    w = np.exp(-x / np.maximum(np.mean(x, axis=1, keepdims=True), EPS))
    return w / w.sum(1, keepdims=True)
