"""Shared paths and read-only access to MSTAR images, classifiers and existing benchmark splits."""

import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def config(name):
    return yaml.safe_load((HERE / name).read_text(encoding="utf-8"))


P = config("protocol.yaml")
OUT = ROOT / P["output"]
NET = P["model"]
TAGS = P["conditions"]
R = P["runtime"]
DEV = "cuda"


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_array(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def signed(*files):
    return {f: digest(HERE / f) for f in ("protocol.yaml", "base056.py", *files)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, d):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(
        json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def reader():
    d = ROOT / P["reader"]
    for f, k in [
        (d / "study.py", "reader_sha"),
        (d / "protocol.yaml", "reader_protocol_sha"),
        (ROOT / "src/advdetect/models/mstar.py", "mstar_model_sha"),
    ]:
        check(digest(f) == P[k], str(f))
    sys.path.insert(0, str(d))
    import study

    check(Path(study.__file__).resolve() == d / "study.py", "wrong data reader")
    check(study.P["manifest"] == P["manifest"] and study.TAGS == TAGS, "dataset")
    study.P["thermal"] = R["thermal"].copy()
    torch.set_num_threads(R["threads"])
    return study


def classifier(d):
    check(d.inventory(NET)[1]["checkpoint_sha256"] == P["weight"], "classifier weight")
    net = d.classifier(NET)
    check(not net.training and not any(p.requires_grad for p in net.parameters()), "unfrozen net")
    return net


def validate(x):
    check(x.dtype == np.float32 and x.shape[1:] == (1, 128, 128), "grayscale inputs")
    check(np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1, "input range")


@contextmanager
def paced(pace):
    pace()
    start = time.monotonic()
    yield
    torch.cuda.synchronize()
    time.sleep(max(R["min_rest"], (time.monotonic() - start) * R["sleep_factor"]))
