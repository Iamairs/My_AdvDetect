"""Read existing examples and capture raw channel vectors and finite differences.

Run in cv_env. Images are never written. Per-role checks permit interruption and resume.
"""

import argparse
import time
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from threadpoolctl import threadpool_limits

from settings import (
    BIND, CENTERS, CFG, DATA, DEST, LEVELS, MODELS, OFFSETS, OPT, OUT, P, PLAN,
    ROOT, SITES, TAGS, bound_pack, capture_identity, checked, ext_records, json_write,
    read_json, require, role_file, sha,
)
from common import verified
from prepare import MstarClassifier, Point, capture, read_images, supplement
from stress_inputs import R, parse_chip
from curvature import energies


def external_images():
    manifest = read_json(checked(DATA / "conversion_manifest.json"))
    chips = []
    for r in ext_records():
        path = ROOT / R["root"] / r["group"] / "raw/test" / r["file"]
        require(sha(path) == r["digest"], path)
        chips.append(parse_chip(path, manifest))
    require(len(chips) == OPT["external_n"], "new vehicle count")
    return np.stack(chips).astype("float32")[:, None] / 255


def load_net(name, device):
    manifest = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    model = manifest["models"][name]
    cfg = read_json(ROOT / model["benchmark"] / model["stage"] / "evaluation_config.json")
    binding = read_json(ROOT / manifest["output_dir"] / f"{name}_binding.json")
    ck = ROOT / cfg["checkpoint"]
    require(sha(ck) == PLAN["models"][name]["checkpoint"] == BIND["files"][str(ck)], "weight")
    require(model["taps"] == binding["taps"], "layer order")
    net = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    taps = [Point(key, "fixed") for key in model["taps"]]
    return net.requires_grad_(False).eval().to(device), taps, cfg, binding


def images(tag, name, normal, other, ev, cfg, binding):
    if tag == "normal":
        return normal
    if tag == "external":
        return other
    if tag in P["supplementary"]:
        return supplement(name, tag, ev, normal)
    path = next(f for p in cfg["archives"] if
                (f := ROOT / p / name / tag / "adv_images.npy").exists())
    require(sha(path) == binding["cache_sha256"][tag], path)
    return np.load(path)


def translate(x, dy, dx):
    h, w = x.shape[-2:]
    py, px = abs(dy), abs(dx)
    padded = F.pad(x, (px, px, py, py), mode="reflect")
    return padded[:, :, py + dy:py + dy + h, px + dx:px + dx + w].contiguous()


def scan(net, taps, x, device):
    channels = [[] for _ in LEVELS]
    for dy, dx in SITES:
        crop = translate(x, dy, dx)
        z, vectors = capture(net, taps, crop.split(OPT["batch"]), device)
        for column, mat in zip(channels, [v.numpy() for v in vectors] + [z], strict=True):
            column.append(mat)
    data = {}
    for key, column in zip(LEVELS, channels, strict=True):
        a = np.stack(column, axis=1)
        data[key] = a[:, 0].copy()
        data["energy_" + key] = energies(a, logits=(key == "logits"))
        if key == "late":
            diff = a[:, :1].astype(float) - a[:, OFFSETS[0]]
            data["first_late"] = np.square(diff).mean((1, 2))
        if key == "logits":
            v = a.astype(float)
            neighbors = v[:, OFFSETS[0]]
            pred = v[:, 0].argmax(1)
            data["vote"] = (neighbors.argmax(2) != pred[:, None]).all(1) & (
                neighbors.mean(1).argmax(1) != pred)
    return data


def check_against_prior(name, tag, current, shifted):
    prior_tag = ("shift1" if tag == "normal" else "reflect_shift_" + tag) if shifted else tag
    oldpath = OUT / "orbit" / name / (prior_tag + ".npz")
    if not oldpath.is_file():
        require(shifted and tag in P["secondary"], "missing original orbit records")
        return {"source": "additional shift"}
    old = bound_pack(oldpath)
    pred = current["logits"].argmax(1)
    require(np.array_equal(old["original"], pred), (name, tag, "center mismatch"))
    require(np.array_equal(old["flips"][:, 0], current["vote"]), "vote mismatch")
    diff = {}
    for key, expected, actual in (
        ("raw", old["raw"], current["energy_late"][:, 0]),
        ("output", old["output"], current["energy_logits"] * current["logits"].shape[1]),
    ):
        diff[key] = float(np.max(np.abs(expected - actual)))
        require(np.allclose(actual, expected, atol=1e-8, rtol=1e-5), (name, tag, key, diff))
    return dict(source=prior_tag, sha256=sha(oldpath), max_abs=diff)


def run(name, normal, extra, device, shifted):
    _, _, ev, _, _ = verified(name)
    stamp = capture_identity(name)
    net, taps, cfg, binding = load_net(name, device)
    sequence = ["normal", *TAGS] + ([] if shifted else ["external"])
    for tag in sequence:
        label = ("shift_" if shifted else "") + tag
        path = role_file(name, label)
        spec = path.with_suffix(".json")
        if path.exists() and spec.exists():
            meta = read_json(spec)
            if meta["source"] == stamp and meta["sha256"] == sha(path):
                print("verified", name, label, flush=True)
                continue
        path.parent.mkdir(parents=True, exist_ok=True)
        a = images(tag, name, normal, extra, ev, cfg, binding)
        require(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, tag)
        chunks = []
        start = time.monotonic()
        for x in torch.from_numpy(a).split(OPT["chunk"]):
            if shifted:
                x = translate(x, *OPT["shift"])
            chunks.append(scan(net, taps, x, device))
        data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        require(all(np.isfinite(c).all() for c in data.values()), "nonfinite")
        audit = check_against_prior(name, tag, data, shifted)
        np.savez(path, **data)
        seconds = time.monotonic() - start
        json_write(spec, dict(model=name, role=label, n=len(a), sha256=sha(path), source=stamp,
                              audit=audit, checkpoint=PLAN["models"][name]["checkpoint"],
                              torch=str(torch.__version__), python=sys.version, device=str(device),
                              seconds=seconds, taps=binding["taps"]))
        print(name, label, len(a), round(seconds, 1), audit.get("max_abs"), flush=True)
        del chunks, a, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--part", choices=("all", "main", "shift"), default="all")
    args = parser.parse_args()
    require(OPT["chunk"] % OPT["batch"] == 0, "aligned chunks")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.__version__, flush=True)
    normal = read_images()[-1]
    require(len(normal) == OPT["normal_n"], "normal count")
    extra = external_images() if args.part != "shift" else None
    with torch.inference_mode(), threadpool_limits(1, user_api="blas"):
        for shifted in (False, True):
            if args.part != "all" and shifted != (args.part == "shift"):
                continue
            for name in args.models:
                run(name, normal, extra, device, shifted)


if __name__ == "__main__":
    main()
