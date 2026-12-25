"""Reuse the original masks and the frozen network on the remaining scenes."""
import argparse
import hashlib
import time

import numpy as np
import torch
import yaml

from common051 import (P, OUT, HERE, Q, TAGS, MODEL, data, require, hashes, setup, inputs,
                       load_result, classifier, panel, representatives, selection)
from capture051 import coordinates, response
from paced051 import SynchronousPace, RUNTIME

H = yaml.safe_load((HERE/"held.yaml").read_text("utf-8"))
K = max(Q["counts"])
HELD = OUT/"held"
ROLES = ["normal", *H["controls"], *TAGS]
SOURCE = hashes("capture051.py", "paced051.py", "runtime.yaml", "held051.py", "held.yaml")


def held_indices():
    a = data.subset(MODEL, "normal")
    screen, cal = panel()
    held = a["fold"] == P["held_fold"]
    require(len(np.unique(a["scene"][held])) == H["all_normal_scenes"], "scene count")
    valid = held.copy()
    for t in TAGS:
        valid &= np.isin(a["ids"], data.subset(MODEL, t)["ids"])
    ix = representatives(a["scene"], valid, P["scene_seed"])
    require(len(ix) == H["common_scenes"], "common scenes")
    b = load_result("external")
    ext = representatives(b["scene"], b["fold"] == P["held_fold"], P["scene_seed"])
    require(len(ext) == H["external_scenes"], "external scenes")
    used = set(a["scene"][np.r_[screen, cal]]) | set(b["scene"][selection("external")[1]])
    require(not used.intersection(a["scene"][ix]) and not used.intersection(b["scene"][ext]),
            "overlap with screen or calibration")
    indices = {"normal":ix, "external":ext}
    for t in ROLES:
        if t in indices:
            continue
        c = load_result(t)
        index = {int(k): j for j,k in enumerate(c["ids"])}
        require(len(index) == len(c["ids"]), t)
        indices[t] = np.array([index[k] for k in a["ids"][ix]])
        for key in ("ids","label","scene","fold"):
            require(np.array_equal(a[key][ix], c[key][indices[t]]), (t, key))
    return indices


def sample(t, normal, ix):
    images, ctx = inputs(t, normal)
    prior = load_result(t)
    for key in ("ids","label","scene","fold","success"):
        require(np.array_equal(ctx[key][ix], prior[key][ix]), (t,key))
    x = np.ascontiguousarray(images[ix])
    require(x.dtype==np.float32 and np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1, t)
    require((prior["fold"][ix] == P["held_fold"]).all(), t+" fold")
    return x


def path(t):
    return HELD/"responses"/(t+".npz")


def meta(t):
    return dict(tag=t, source=SOURCE, weight=P["weight"], count=K, fold=P["held_fold"])


def load_response(t, ix, x):
    record = data.read_pack(path(t), dict(meta(t), images=hashlib.sha256(x).hexdigest()))
    require(np.array_equal(ix, record["index"]) and np.array_equal(record["coords"], coordinates(K)), t)
    return record


def gather(net, pace, t, ix, x):
    dest = path(t)
    if dest.exists() and dest.with_suffix(".json").exists():
        load_response(t, ix, x)
        print("verified", t, flush=True)
        return
    coords = coordinates(K)
    print("held start", t, len(ix), flush=True)
    start = time.perf_counter()
    z, delta = response(net, x, coords, pace, Q["batch"])
    require(np.isfinite(z).all() and np.isfinite(delta).all(), t)
    flat = x.reshape(len(x), -1)
    same = flat[:,coords[:,0]] == flat[:,coords[:,1]]
    error = float(np.abs(delta[same]).max(initial=0))
    require(error < Q["min_logit_diff"]/2, ("numerical drift", error))
    changed = int((z.argmax(1)!=load_result(t)["pred"][ix]).sum())
    info = dict(meta(t), n=len(ix), images=hashlib.sha256(x).hexdigest(), seconds=time.perf_counter()-start,
                peak_C=pace.maximum, cooling=pace.rest, max_tie_error=error, changed=changed,
                fp32=True, torch=str(torch.__version__))
    data.store_pack(dest, dict(index=ix, coords=coords, z=z, delta=delta), info)
    print(t, "saved", "changed", changed, "tie error", error, flush=True)


def main(tags):
    setup()
    require(data.read(OUT/"gate.json")["passed"], "screen")
    require(RUNTIME["thermal"]["limit"] <= data.P["thermal"]["limit"], "thermal")
    data.P["thermal"] = RUNTIME["thermal"].copy()
    selections = held_indices()
    normal, net, pace = data.clean("normal"), classifier(), SynchronousPace()
    for t in tags:
        ix = selections[t]
        gather(net, pace, t, ix, sample(t, normal, ix))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    require(set(args.tags) <= set(ROLES), "unknown role")
    main(args.tags or ROLES)
