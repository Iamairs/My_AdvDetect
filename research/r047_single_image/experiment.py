"""Read-only bindings for the single-model experiment."""
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.r046_conditional_direction import study as data

P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
MODEL, OUT, TAGS = P["model"], ROOT / P["output"], data.TAGS
DEV = data.DEV
require = data.require
require(data.digest(data.HERE / "study.py") == P["source_reader_sha256"], "data reader")
require(data.digest(data.CONFIG) == P["source_config_sha256"], "data configuration")
require(MODEL == "resnet18", "only ResNet18")


def identity(*files):
    return {p: data.digest(HERE / p) for p in ("protocol.yaml", "experiment.py", "methods.py", *files)}


def classifier():
    require(data.inventory(MODEL)[1]["checkpoint_sha256"] == P["weight_sha256"], MODEL)
    net = data.classifier(MODEL)
    require(net.backbone.conv1.stride == (2, 2) and net.backbone.fc.in_features == 512, MODEL)
    return net


def arrays(parts):
    result = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    require(all(np.isfinite(v).all() for v in result.values()), "nonfinite")
    return result


def to_numpy(d):
    return {k: v.detach().cpu().numpy() for k, v in d.items()}


def sections(n, pace):
    for i in range(0, n, P["batch"]):
        pace()
        yield slice(i, min(i + P["batch"], n))


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a) if a.flags.writeable else a.copy()).to(DEV)


def to_csv(name, rows):
    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8")
    return frame


def cluster_weights(scene):
    _, g = np.unique(scene, return_inverse=True)
    n = int(g.max()) + 1
    rng = np.random.default_rng(P["seed"])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=P["bootstrap"])
    return weights.astype(float), g


def cluster_means(values, group, weights):
    sums = np.bincount(group, values, minlength=weights.shape[1])
    sizes = np.bincount(group, minlength=weights.shape[1])
    return (weights @ sums) / (weights @ sizes)


def interval(v):
    return np.quantile(v, [.025, .975]).tolist()
