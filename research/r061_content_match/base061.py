"""Bind the earlier ResNet18 and archived inputs. No modification to old outputs."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT/P["output"]
OLD = ROOT/P["archive"]
D, R, M, G = (P[k] for k in ("data","runtime","metrics","pilot_gate"))
for file, sha in P["bind"].items():
    if hashlib.sha256((ROOT/file).read_bytes()).hexdigest() != sha:
        raise ValueError(file)
sys.path[:0] = [str(ROOT/P["reader"]), str(ROOT/P["response"]), str(ROOT), str(ROOT/"src")]
from base057 import (
    source, checked_model, check, read, write, digest, hash_array, INFO, load_group,
    validate, DEV, paced,
)
from response052 import Probe, K

check(P["model"] == INFO["model"] and P["weight"] == INFO["weight"]
      and P["manifest"] == INFO["digest"], "wrong archive")


def setup():
    torch.set_num_threads(R["threads"])
    torch.manual_seed(D["seed"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def identity(*names):
    return {f: digest(HERE/f) for f in ("protocol.yaml","base061.py","pairs061.py",*names)}


def archive(name):
    loc = OLD/(name+".npz")
    meta = read(loc.with_suffix(".json"))
    check(meta["weight"] == INFO["weight"] and meta["sha256"] == digest(loc), loc)
    for filename, stamp in meta["source"].items():
        check(digest(ROOT/P["response"]/filename) == stamp, filename)
    if name == "basis":
        check(meta["sha256"] == P["basis"] and meta["manifest"] == INFO["digest"]
              and meta["dataset"] == INFO["data"], "basis")
    else:
        check(meta["basis"] == P["basis"] and name == f"scores/{meta['split']}/{meta['tag']}", name)
    with np.load(loc, allow_pickle=False) as z:
        return dict(z), meta


def old_target(d, normal, name):
    tag = D["primary"]
    ref = d.subset(name, tag)
    x = d.cached(name, tag, normal)
    _, binding = d.archive.inventory(name)
    check(len(x)==len(normal) and np.array_equal(ref["scene"], d.subset(P["model"],"normal")["scene"]), "length or scene")
    check(np.array_equal(ref["ids"], np.arange(len(x))), "old order")
    return x, ref, dict(source=name, sha256=binding["cache_sha256"][tag],
                         weight=binding["checkpoint_sha256"], pixels=hash_array(x))


def score(probe, basis, arr, pace):
    """Single-image score used by r052. Only weight responses, no input gradients."""
    validate(arr)
    result = []
    for batch in torch.from_numpy(arr).split(R["batch"]):
        with paced(pace):
            z, _, j = probe.derivative(batch.to(DEV))
            z = z.cpu().numpy()
            j = j[:,:,0].cpu().numpy()
        quiet = j @ basis
        s = np.einsum("ntd,ntd->n",quiet,quiet,dtype=float) / np.maximum(
            np.einsum("ntd,ntd->n",j,j,dtype=float), K["floor"])
        top = np.sort(z, axis=1)[:,-2:]
        result.append(np.column_stack((s,top[:,0]-top[:,1],z.argmax(1))))
    out = np.concatenate(result)
    check(np.isfinite(out).all() and (out[:,0]>0).all(), "score")
    return dict(share=out[:,0], gap=out[:,1], pred=out[:,2].astype(int))


def basis_matrix():
    params, _ = archive("basis")
    v = params["kernel_basis"]
    return np.ascontiguousarray(v[:,:int(len(v)*K["quiet_fraction"])])


def cut(s, alpha):
    k = int(np.ceil((len(s)+1)*(1-alpha)))
    check(k<=len(s), "not enough calibration examples")
    return float(np.sort(s)[k-1])
