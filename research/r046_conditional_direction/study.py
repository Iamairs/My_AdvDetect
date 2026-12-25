"""r046 data boundaries, locked classifiers and read-only cache access."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from functools import lru_cache

import numpy as np
from PIL import Image
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "research/r041_aspect_evidence")]
CONFIG = HERE / "protocol.yaml"
P = yaml.safe_load(CONFIG.read_text("utf-8"))
OUT, DATA, PRIOR = (ROOT / P[k] for k in ("output", "data", "prior"))
MODELS = P["primary"] + P["extensions"]
TAGS = P["conditions"]
DEV = P["device"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, sha):
    require(digest(path) == sha, path)
    return path


def read(path):
    return json.loads(path.read_text("utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    tmp.replace(path)


def signatures(*names):
    return {name: digest(HERE / name) for name in ("study.py", "protocol.yaml", *names)}


def store_pack(path, arrays, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)
    write(path.with_suffix(".json"), dict(meta, sha256=digest(path)))


def read_pack(path, expected=None):
    meta = read(path.with_suffix(".json"))
    if expected:
        require(all(meta[k] == v for k, v in expected.items()), f"stale {path}")
    with np.load(checked(path, meta["sha256"]), allow_pickle=False) as f:
        return dict(f)


class Pace:
    """Read NVML on this Windows laptop. No clock, fan or power settings are changed."""

    def __init__(self):
        self.last = 0
        self.maximum = 0
        self.rest = 0
        self.api = None
        if DEV == "cuda" and sys.platform == "win32":
            self.api = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
            self.gpu = ctypes.c_void_p()
            require(self.api.nvmlInit_v2() == 0, "NVML")
            require(self.api.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.gpu)) == 0, "GPU")

    def __call__(self):
        policy = P["thermal"]
        if self.api is None or time.monotonic() - self.last < policy["interval"]:
            return
        while True:
            self.last = time.monotonic()
            value = ctypes.c_uint()
            status = self.api.nvmlDeviceGetTemperature(self.gpu, 0, ctypes.byref(value))
            require(status == 0, "temperature")
            self.maximum = max(self.maximum, value.value)
            if value.value <= policy["limit"]:
                return
            time.sleep(policy["pause"])
            self.rest += time.monotonic() - self.last


@lru_cache(None)
def manifest():
    return read(checked(DATA / "conversion_manifest.json", P["manifest"]))


@lru_cache(None)
def records():
    rows = sorted(manifest()["records"], key=lambda r: r["output"])
    require(len({r["png_sha256"] for r in rows}) == len(rows), "duplicate image")
    src = [r for r in rows if r["model_split"] != "test"]
    test = [r for r in rows if r["model_split"] == "test"]
    require(all(int(r["depression_degrees"]) == 17 for r in src), "source")
    require(all(int(r["depression_degrees"]) == 15 for r in test), "test")
    cfg = P["source"]
    scenes = np.array([r["parent_scene"] for r in src])
    groups = np.random.default_rng(cfg["seed"]).permutation(np.unique(scenes))
    dev, cal, fit = np.split(groups, [cfg["dev_scenes"], cfg["dev_scenes"] + cfg["cal_scenes"]])
    require(not set(groups) & {r["parent_scene"] for r in test}, "source leakage")
    result = {"normal": test}
    for key, ids in (("fit", fit), ("dev", dev), ("cal17", cal)):
        result[key] = [src[i] for i in np.flatnonzero(np.isin(scenes, ids))]
    require(sum(map(len, result.values())) == len(rows), "split size")
    return result


def labels(key):
    return np.asarray([manifest()["class_to_index"][r["class"]] for r in records()[key]])


def clean(key):
    chips = []
    for row in records()[key]:
        with Image.open(checked(DATA / row["output"], row["png_sha256"])) as im:
            chips.append(np.asarray(im.convert("L")))
    return np.stack(chips).astype(np.float32)[:, None] / 255


@lru_cache(None)
def external_records():
    return read(checked(ROOT / P["external"], P["external_hash"]))


def external():
    from stress_inputs import R, parse_chip
    chips = []
    for row in external_records():
        p = ROOT / R["root"] / row["group"] / "raw/test" / row["file"]
        chips.append(parse_chip(checked(p, row["digest"]), manifest()))
    return np.stack(chips).astype(np.float32)[:, None] / 255


@lru_cache(None)
def context(name):
    path = checked(PRIOR / name / "context.npz", P["context"][name])
    with np.load(path) as f:
        # No azimuth, galleries, or features are passed on.
        result = {k: f[k] for k in ("ids", "scene", "fold", "pred", "label", "role", "success")}
    rows = records()["normal"]
    scenes = np.array([r["parent_scene"] for r in rows])
    groups = np.random.default_rng(P["fold_seed"]).permutation(np.unique(scenes))
    fold = {s: i for i, part in enumerate(np.array_split(groups, 3)) for s in part}
    require(set(result["role"]) == {"normal", "external", *TAGS}, name)
    for tag in np.unique(result["role"]):
        j = result["role"] == tag
        ids = result["ids"][j]
        if tag == "external":
            s = [r["scene"] for r in external_records()]
            y = [r["idx"] for r in external_records()]
        else:
            s = scenes[ids]
            y = labels("normal")[ids]
        require(np.array_equal(result["scene"][j], s) and np.array_equal(result["label"][j], y), tag)
        require(np.array_equal(result["fold"][j], [fold[k] for k in s]), tag)
        if tag not in ("cw", "deepfool"):
            require(np.array_equal(ids, np.arange(len(y))), tag)
        else:
            from common import BIND
            require(np.array_equal(ids, BIND["ids"]), tag)
    return result


def subset(name, tag):
    ctx = context(name)
    return {k: a[ctx["role"] == tag] for k, a in ctx.items() if k != "role"}


@lru_cache(None)
def inventory(name):
    plan = yaml.safe_load((ROOT / P["inventory"]).read_text("utf-8"))
    spec = plan["models"][name]
    cfg = read(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
    binding = read(ROOT / plan["output_dir"] / f"{name}_binding.json")
    require(binding["dataset_sha256"] == P["manifest"] and binding["stage"] == spec["stage"], name)
    require(binding["checkpoint_sha256"] == read(PRIOR / name / "audit.json")["checkpoint"], name)
    return cfg, binding


def classifier(name):
    from advdetect.models.mstar import MstarClassifier
    cfg, binding = inventory(name)
    ck = checked(ROOT / cfg["checkpoint"], binding["checkpoint_sha256"])
    net = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    require(net.classes == manifest()["class_names"], name)
    return net.eval().requires_grad_(False).to(DEV)


def cached(name, tag, normal):
    cfg, binding = inventory(name)
    if tag in ("cw", "deepfool"):
        from prepare import supplement
        a = supplement(name, tag, {"label": labels("normal")}, normal)
    else:
        p = next(q for base in cfg["archives"] if (q := ROOT / base / name / tag / "adv_images.npy").exists())
        a = np.load(checked(p, binding["cache_sha256"][tag]), mmap_mode="c")
    require(a.dtype == np.float32 and a.shape == (len(subset(name, tag)["ids"]), *normal.shape[1:]), tag)
    require(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, tag)
    return a


def audit():
    from common import SUP
    OUT.mkdir(exist_ok=True, parents=True)
    parts = {}
    for key, rows in records().items():
        parts[key] = {"n": len(rows), "scenes": len({r["parent_scene"] for r in rows}),
                      "files": [r["output"] for r in rows]}
        print(key, parts[key]["n"], parts[key]["scenes"], flush=True)
    info = {}
    for name in MODELS:
        cfg, b = inventory(name)
        ctx = context(name)
        info[name] = dict(weight=str((ROOT / cfg["checkpoint"]).relative_to(ROOT)),
                          sha256=b["checkpoint_sha256"], cache_sha256=b["cache_sha256"],
                          success=int(ctx["success"].sum()))
        print(name, info[name]["success"], flush=True)
    require(sum(r["success"] for r in info.values()) == 67391, "common denominator")
    write(OUT / "data.json", dict(source=signatures(), models=info, parts=parts,
                                  dataset=manifest()["dataset_version"], supplement=digest(SUP),
                                  torch=str(torch.__version__), numpy=np.__version__,
                                  python=sys.version, device=torch.cuda.get_device_name()))


if __name__ == "__main__":
    audit()
