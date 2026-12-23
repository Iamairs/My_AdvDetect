"""Untouched, held-out vehicle serials, matched ordinary corruptions and transfer cache."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from common import ROOT, CFG, S, P, OUT, HERE, DATA, BIND, read_json, require, sha, split

sys.path.insert(1, str(ROOT / "src/advdetect/datasets"))
from phoenix import read_header, read_display_amplitude
from mstar_display import amplitude_to_gray

EXT = yaml.safe_load((HERE / "extension.yaml").read_text("utf8"))
R = EXT["external"]
X = EXT["predeclared"]
PARAMS = yaml.safe_load((HERE / "response.yaml").read_text("utf8"))
T = PARAMS["stress"]
PREV = ROOT / PARAMS["transfer_config"]
require(sha(PREV) == BIND["files"][str(PREV)], "prior configuration")
TRANSFER = yaml.safe_load(PREV.read_text("utf8"))


def parse_chip(file, manifest):
    gray = np.rint(
        amplitude_to_gray(
            read_display_amplitude(file),
            manifest["display_bounds"],
            manifest["gray_representation"],
        )
        * 255.0
    ).astype(np.uint8)
    im = Image.fromarray(gray)
    shape = (manifest["image_size"],) * 2
    if im.size != shape:
        im = im.resize(shape, Image.Resampling.LANCZOS)
    return np.array(im)


def eoc():
    manifest = read_json(DATA / "conversion_manifest.json")
    records = manifest["records"]
    known = {(r["class"], r["target_serial"].lower()) for r in records}
    hashes = {r["source_sha256"] for r in records}
    used = {r["parent_scene"] for r in records if r["model_split"] != "test"}
    soc = sorted([r for r in records if r["model_split"] == "test"], key=lambda r: r["output"])
    scenes = np.array([r["parent_scene"] for r in soc])
    parts = split(scenes)
    assignment = {scene: k for k, part in enumerate(parts) for scene in scenes[part]}
    # These are unseen serials, not new acquisition scenes. Same-parent SOC test rows
    # always enter the evaluation fold, never the adaptation or calibration fold.
    pixels = set()
    for r in soc:
        with Image.open(DATA / r["output"]) as im:
            pixels.add(hashlib.sha256(np.array(im.convert("L")).tobytes()).hexdigest())
    for i in np.linspace(0, len(soc) - 1, R["cross_check_soc_count"], dtype=int):
        r = soc[i]
        chip = parse_chip(Path(manifest["raw_root"]) / r["source"], manifest)
        with Image.open(DATA / r["output"]) as im:
            require(np.array_equal(chip, np.asarray(im)), r["output"])
    meta = []
    imgs = []
    for ds in R["datasets"]:
        folder = ROOT / R["root"] / ds / "raw/test"
        for f in sorted(folder.glob("*/*")):
            label = f.parent.name.split("-")[0]
            if label not in R["labels"] or not f.is_file():
                continue
            h = read_header(f)[0]
            if float(h["DesiredDepression"]) != R["depression"]:
                continue
            serial = h["TargetSerNum"].lower()
            sc = h["ParentScene"]
            if R["exclude_known_identity"] and (label, serial) in known:
                continue
            if R["exclude_shared_scene"] and sc in used:
                continue
            digest = sha(f)
            require(digest not in hashes, f)
            hashes.add(digest)
            pic = parse_chip(f, manifest)
            px = hashlib.sha256(pic.tobytes()).hexdigest()
            require(px not in pixels, f)
            pixels.add(px)
            fold = assignment[sc]
            require(
                sc not in scenes[parts[(fold + 1) % 3]] and sc not in scenes[parts[(fold + 2) % 3]],
                sc,
            )
            meta.append(
                dict(
                    group=ds,
                    label=label,
                    idx=manifest["class_to_index"][label],
                    serial=serial,
                    az=float(h["TargetAz"]) % 360,
                    scene=sc,
                    fold=fold,
                    file=f.relative_to(folder).as_posix(),
                    digest=digest,
                )
            )
            imgs.append(pic)
    (OUT / "unseen_serials.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf8")
    print(
        "same elevation, held-out serials",
        len(meta),
        len(set(r["serial"] for r in meta)),
        flush=True,
    )
    return meta, np.stack(imgs).astype("float32")[:, None] / 255


def transfer(name, amount, normal):
    root = ROOT / TRANSFER["cache_root"] / name / f"linf_{amount}_255"
    ids = np.asarray(BIND["ids"])
    images = []
    offset = 0
    for path in sorted(root.glob("batch_*.npz")):
        meta = read_json(path.with_suffix(".json"))
        require(meta["sha256"] == sha(path), path)
        with np.load(path) as f:
            selected = ids[offset : offset + len(f["ids"])]
            require(np.array_equal(f["ids"], selected), "cache order")
            x = f["images"]
            require(np.all((x >= 0) & (x <= 1)), "image bounds")
            d = np.abs(x - normal[selected]).reshape(len(x), -1).max(1)
            require(
                d.max() <= amount / 255 + 1e-6 and np.allclose(d, f["linf"], atol=1e-6),
                "transfer budget",
            )
            images.append(x)
            offset += len(x)
    require(offset == len(ids), name)
    return np.concatenate(images)


def transform(a, key, seed, example=None):
    rng = np.random.default_rng(seed)
    if key in ["shift1", "reflect_shift"]:
        return np.pad(a, ((0, 0), (0, 0), (0, 0), (1, 0)), mode="reflect")[:, :, :, :-1].copy()
    if key == "halfpixel":
        return (a + transform(a, "shift1", seed)) * 0.5
    if key in ["quantize7", "uint8"]:
        levels = T["quantization_levels"] if key == "quantize7" else 255
        return np.rint(a * levels) / levels
    if key == "brightness":
        return (a * T["brightness"]).clip(0, 1)
    if key in ["gaussian4", "speckle"]:
        rng_noise = rng.standard_normal(a.shape, dtype=np.float32)
        sigma = T["gaussian_std"] if key == "gaussian4" else a * T["speckle_std"]
        return (a + rng_noise * sigma).clip(0, 1)
    if key == "benign_mix":
        return transform(
            transform(transform(a, "brightness", seed), "shift1", seed), "speckle", seed
        )
    if key in ["matched_sign", "matched_cw"]:
        # Permute a cached residual within each image, maintaining its histogram before clipping.
        require(example is not None, key)
        d = (example - a).reshape(len(a), -1)
        return (a + rng.permuted(d, axis=1).reshape(a.shape)).clip(0, 1)
    raise KeyError(key)


if __name__ == "__main__":
    meta, _ = eoc()
    print({s: sum(r["serial"] == s for r in meta) for s in set(r["serial"] for r in meta)})
