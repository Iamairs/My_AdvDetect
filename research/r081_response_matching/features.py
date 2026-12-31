"""复用 r074 的已核验读数，只在 GPU 补提原图中层，逐批对照深层输出。"""
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
TARGET = P["target"]
sys.path.insert(0, str(ROOT / P["archive"]))
from base074 import (b, DEV, data, classifier, Readout, hash_array, digest, check, read,
                     write, stamp, unpack, pack, cutoff, paced, CFG, SEEDS)
import calibrate074 as cal
import scope074 as ev
from gpu074 import Pace, runtime

CACHE = OUT / "features"
TRAIN = ["fit", "dev", "normal"]


def source_path(tag):
    return cal.path(TARGET, tag) if tag in TRAIN else ev.path(TARGET, tag)


def identity(tag):
    return dict(source=digest(source_path(tag)), code=digest(HERE/"features.py"),
                config=digest(HERE/"protocol.yaml"), target=TARGET, tag=tag)


def load(tag):
    return unpack(CACHE/(tag+".npz"), identity(tag))


def load_input(d, raw, tag, g):
    if tag in ("fit", "dev"):
        x = b.load_clean(d, tag)[0].cpu().numpy()
        np.testing.assert_array_equal(g["ids"], b.split(d)[tag])
    elif tag == "normal":
        x = raw
        np.testing.assert_array_equal(g["ids"], np.arange(len(x)))
    else:
        full, meta = ev.raw_group(TARGET, tag, d, raw)
        loc = {j:i for i,j in enumerate(meta["ids"])}
        ii = [loc[j] for j in g["ids"]]
        for key in ["ids", "label", "fold", "scene"]:
            np.testing.assert_array_equal(meta[key][ii],g[key])
        x = full[ii]
    check(hash_array(x) == read(source_path(tag).with_suffix(".json"))["pixels"], tag)
    return x


def descriptors(x, z):
    a = x[:,0]
    logs = np.sort(z, axis=1)
    simple = np.stack([a.mean((1,2)), a.std((1,2)), logs[:,-1]-logs[:,-2]], axis=1)
    n = P["border_grid"]
    k = a.shape[-1]//n
    patches = a.reshape(len(a),n,k,n,k).transpose(0,1,3,2,4)
    edge = np.ones((n,n),bool)
    edge[1:-1,1:-1] = False
    blocks = patches[:,edge]
    border = np.concatenate([blocks.mean((2,3)), blocks.std((2,3)),
                             np.abs(np.diff(blocks,axis=2)).mean((2,3)),
                             np.abs(np.diff(blocks,axis=3)).mean((2,3))], axis=1)
    return simple, border


@torch.inference_mode()
def collect(tags):
    b.setup()
    check(DEV == "cuda" and torch.cuda.is_available(), "requires GPU")
    if tags == TRAIN:
        d = data()
        raw = d.clean("normal")
        cal.frozen()
    else:
        check(ev.LOCK.exists() and ev.DONE.exists(), "archive")
        ev.require_unchanged()
        check(tags == ev.groups(TARGET), "scope")
        d,raw,_ = ev.bind(runtime())
    pace = Pace(d)
    pace.queue = OUT / "temperature.json"
    reader = Readout(TARGET, classifier(TARGET))
    maps = []
    def tap(module, args, out):
        maps.append(out.mean((-2,-1)))
    hook = reader.net.backbone.get_submodule(P["context"]).register_forward_hook(tap)
    for tag in tags:
        file = CACHE/(tag+".npz")
        if file.with_suffix(".json").exists():
            load(tag)
            continue
        if tag not in TRAIN:
            check(ev.verified(TARGET, tag, digest(ev.LOCK)) ==
                  read(ev.DONE)["groups"][TARGET][tag], tag)
        g = unpack(source_path(tag), dict(target=TARGET, tag=tag))
        x = load_input(d,raw,tag,g)
        mask = np.isin(g["fold"],P["folds"]) if "fold" in g else np.ones(len(x),bool)
        keys = ["ids","label","scene","pred","signed","z","delta_R","delta_F",*P["baselines"]]
        if "fold" in g:
            keys.append("fold")
        row = {k:g[k][mask] for k in keys}
        x = x[mask]
        del g
        row["simple"], row["border"] = descriptors(x,row["z"])
        middle, last, logits = [], [], []
        for part in torch.from_numpy(x).split(P["feature_batch"]):
            with paced(pace):
                f,z = reader(part.to(DEV))
                middle.append(maps.pop().cpu().numpy())
                last.append(f.cpu().numpy())
                logits.append(z.cpu().numpy())
        row["middle"] = np.concatenate(middle)
        check(not maps and row["middle"].shape == (len(x),256), tag)
        logit = np.concatenate(logits)
        np.testing.assert_array_equal(logit.argmax(1),row["pred"])
        errors = dict(logit=float(abs(logit-row["z"]).max()),
                      signed=float(abs(np.concatenate(last)-row["signed"]).max()))
        check(max(errors.values()) < 0.001, errors)
        check(all(np.isfinite(v).all() for v in row.values() if v.dtype.kind=="f"),tag)
        pack(file,row,dict(**identity(tag),n=len(x),errors=errors,device=DEV))
        print(stamp(),tag,len(x),errors,"peak",pace.maximum,flush=True)
    hook.remove()


if __name__ == "__main__":
    collect(TRAIN)
