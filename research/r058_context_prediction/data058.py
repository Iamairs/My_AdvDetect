"""Frozen single-image features. No classifier updates, no new adversarial inputs."""
import hashlib
import sys
import time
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
READER = ROOT / P["reader"]
for name, expected in P["bind"].items():
    if hashlib.sha256((READER / name).read_bytes()).hexdigest() != expected:
        raise ValueError(name)
sys.path.insert(0, str(READER))
from base057 import (
    INFO, S, TAGS, HEAD, check, source, checked_model, load_group, paced,
    read, write, validate, hash_array, digest, DEV, RUN,
)
from readout056 import threshold, scan, auc

check(INFO["weight"] == P["weight"] and P["model"] == "resnet18", "weight")
check(P["batch"] == RUN["original_batch"], "batch")
GROUPS = ["normal", *TAGS, *P["controls"]]
INPUTS = [*P["source_counts"], *GROUPS]
KEYS = ["ids", "scene", "label", "fold", "pred", "success"]
BLOCKS = ["c1", "c2", "c3", "early", "signed", "deep"]


def signature(*files):
    return {f: digest(HERE / f) for f in ("protocol.yaml", "data058.py", *files)}


def path(tag):
    return OUT / "frozen" / (tag + ".npz")


def binding(tag):
    return dict(tag=tag, version=signature(), classifier=INFO["weight"], dataset=INFO["digest"],
                reference=HEAD["input_packs"].get(tag))


def load(tag):
    return source().read_pack(path(tag), binding(tag))


def split(normal):
    scenes = np.unique(normal["scene"][normal["fold"] == S["fit"]])
    return np.array_split(np.random.default_rng(P["screen_seed"]).permutation(scenes), 2)


def subset(a, mask):
    return {k: v[mask] for k, v in a.items()}


def design(phase, controls=False):
    """The development split never contains a calibration or evaluation scene."""
    n = load("normal")
    if phase == "screen":
        cal, valid = split(n)
    elif phase == "check":
        cal, valid = [np.unique(n["scene"][n["fold"] == S[k]]) for k in ("calibration", "test")]
    else:
        raise ValueError(phase)
    check(not set(cal) & set(valid), "scene overlap")
    result = {"cal": subset(n, np.isin(n["scene"], cal))}
    for tag in GROUPS if controls else ["normal", "external", *TAGS]:
        a = n if tag == "normal" else load(tag)
        take = np.isin(a["scene"], valid)
        check(np.all(a["fold"][take] == S["fit" if phase == "screen" else "test"]), tag)
        result[tag] = subset(a, take)
    if phase == "check":
        check([len(result[k]["ids"]) for k in ("cal", "normal", "external")] ==
              [S["counts"][1], S["counts"][2], S["external"]], "counts")
    return result


@torch.inference_mode()
def encode(net, images):
    """Keep the input to the last ReLU before it is overwritten in place."""
    if net.training or images.requires_grad:
        raise ValueError("frozen inference only")
    captures = []

    def record(_, args):
        captures.append(args[0].mean((-1, -2)))

    block = net.backbone.layer4[-1]
    handle = block.relu.register_forward_pre_hook(record)
    early = []
    hook = net.backbone.layer4[0].register_forward_hook(
        lambda _, __, out: early.append(out.mean((-1, -2)))
    )
    try:
        z, maps = net.forward_with_stages(images)
    finally:
        hook.remove()
        handle.remove()
    check(len(captures) == 2 and len(early) == 1, "ResNet BasicBlock changed")
    c1, c2, c3, deep = (m.mean((-1, -2)) for m in maps)
    return dict(c1=c1, c2=c2, c3=c3, early=early[0], signed=captures[-1], deep=deep, z=z)


def capture(net, images, pace, ref=None):
    validate(images)
    rows = {}
    for start in range(0, len(images), P["batch"]):
        sl = slice(start, start + P["batch"])
        with paced(pace):
            out = encode(net, torch.from_numpy(np.array(images[sl])).to(DEV))
            for key, v in out.items():
                rows.setdefault(key, []).append(v.cpu().numpy())
    values = {key: np.concatenate(v) for key, v in rows.items()}
    if ref is not None:
        check(np.array_equal(values["z"], ref["initial"]), "frozen logits changed")
    check(all(np.isfinite(v).all() for v in values.values()), "nonfinite")
    return values


def main():
    d, net = source(), checked_model()
    normal = d.clean("normal")
    pace = d.Pace()
    audit = dict(version=signature(), inputs=INFO, python=sys.version, numpy=np.__version__,
                 torch=str(torch.__version__), device=torch.cuda.get_device_name(), groups={})
    head = {k: v.cpu().numpy() for k, v in net.backbone.fc.state_dict().items()}
    d.store_pack(path("head"), head, binding("head"))
    for tag in INPUTS:
        start = time.perf_counter()
        meta = binding(tag)
        if not path(tag).with_suffix(".json").exists():
            if tag in P["source_counts"]:
                x = d.clean(tag)
                check(len(x) == P["source_counts"][tag], tag)
                a = capture(net, x, pace)
                a.update(label=d.labels(tag), scene=np.array([r["parent_scene"] for r in d.records()[tag]]),
                         pred=a["z"].argmax(1))
            else:
                x, ref = load_group(d, normal, tag)
                a = capture(net, x, pace, ref)
                a.update({k: ref[k] for k in KEYS})
                check(np.array_equal(a["z"].argmax(1), a["pred"]), tag)
                if "serial" in ref:
                    a["serial"] = ref["serial"]
            d.store_pack(path(tag), a, {**meta, "pixels": hash_array(x)})
            del x, a
        a = load(tag)
        check(np.allclose(a["deep"] @ head["weight"].T + head["bias"], a["z"], atol=0.0001), tag)
        audit["groups"][tag] = dict(**read(path(tag).with_suffix(".json")), n=len(a["z"]),
                                    nscenes=len(set(a["scene"])), z=hash_array(a["z"]))
        print(tag, len(a["z"]), round(time.perf_counter()-start, 2), "s", pace.maximum, flush=True)
    check(len(set.union(*(set(load(k)["scene"]) for k in [*P["source_counts"], "normal"]))) ==
          sum(audit["groups"][k]["nscenes"] for k in [*P["source_counts"], "normal"]), "overlap")
    audit["maximum_temperature"] = pace.maximum
    write(OUT / "inventory.json", audit)
    print("verified", {k: len(v["z"]) for k, v in design("screen").items()})


if __name__ == "__main__":
    main()
