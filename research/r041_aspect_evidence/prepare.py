"""Capture only pre-existing outputs and their one-pixel translations, with source audits."""

import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from threadpoolctl import threadpool_limits
from common import (
    ROOT,
    OUT,
    P,
    S,
    CFG,
    PLAN,
    BIND,
    TOKEN,
    DATA,
    MODELS,
    verified,
    layout,
    read_json,
    require,
    sha,
    CONFIG,
)

sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from advdetect.models.mstar import MstarClassifier
from research.r024_csrd_model_discovery.discover import Point, capture


def read_images():
    path = DATA / "conversion_manifest.json"
    rec = read_json(path)["records"]
    split_path = ROOT / BIND["config"]["frozen_output_root"] / "split.json"
    require(sha(split_path) == BIND["files"][str(split_path)], "split checksum")
    split = read_json(split_path)
    require(split["dataset_manifest_sha256"] == sha(path), "manifest")
    require(split["evaluation_ids"] == BIND["ids"], "supplement order")
    cache = {}
    test = []
    for r in sorted(rec, key=lambda r: r["output"]):
        f = DATA / r["output"]
        require(sha(f) == r["png_sha256"], f)
        with Image.open(f) as im:
            x = np.array(im.convert("RGB").convert("L"))
        cache[r["png_sha256"]] = x
        if r["model_split"] == "test":
            test.append((r["output"], x))
    paths, normal = zip(*test)
    require(list(paths) == split["test_paths"], "image order")
    return cache, list(paths), np.stack(normal).astype("float32")[:, None] / 255


def shape(images):
    # Fixed local averaging on a central crop. No access to class, file name or azimuth.
    n, _, h, w = images.shape
    d = S["crop"]
    p = S["pool"]
    y = (h - d) // 2
    x = (w - d) // 2
    z = (
        images[:, 0, y : y + d, x : x + d]
        .reshape(n, d // p, p, d // p, p)
        .mean((2, 4))
        .reshape(n, -1)
    )
    z -= z.mean(1, keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), S["eps"])


def supplement(name, role, ev, normal):
    src = ROOT / BIND["config"]["cache_root"] / name / role
    packs = []
    start = 0
    for p in sorted(src.glob("batch_*.npz")):
        meta = read_json(p.with_suffix(".json"))
        require(meta["binding_token"] == TOKEN and sha(p) == meta["sha256"], p)
        require(meta["model"] == name and meta["attack_config"]["name"] == role, role)
        with np.load(p) as d:
            ids = d["ids"]
            need = np.array(BIND["ids"][start : start + len(ids)])
            require(np.array_equal(ids, need) and np.array_equal(ev["label"][ids], d["labels"]), p)
            delta = (d["images"] - normal[ids]).reshape(len(ids), -1)
            require(np.allclose(np.linalg.norm(delta, axis=1), d["l2"], atol=1e-5), p)
            require(np.allclose(abs(delta).max(1), d["linf"], atol=1e-6), p)
            packs.append(d["images"])
            start += len(ids)
    require(start == len(BIND["ids"]), role)
    return np.concatenate(packs)


def capture_block(net, taps, images, device, bank):
    with torch.inference_mode():
        logits, feats = capture(net, taps, images.split(P["batch"]), device)
    h = [(t.numpy() - bank[f"mean{l}"]) @ bank[f"proj{l}"] for l, t in enumerate(feats)]
    return logits, h


def translated(net, taps, x, device, bank):
    pad = max(abs(k) for shift in S["translations"] for k in shift)
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    h, w = x.shape[-2:]
    logits = []
    layers = []
    for dy, dx in S["translations"]:
        q = padded[:, :, pad + dy : pad + dy + h, pad + dx : pad + dx + w]
        z, hh = capture_block(net, taps, q, device, bank)
        layers.append(hh)
        logits.append(z)
    views = np.array(logits)
    avg = [np.mean(zz, axis=0) for zz in zip(*layers)]
    spread = np.column_stack([np.var(zz, axis=0).mean(1) for zz in zip(*layers)])
    return dict(
        views=views.transpose(1, 0, 2), spread=spread, **{f"mean{l}": v for l, v in enumerate(avg)}
    )


def model(name, images, paths, normal, device):
    src, bank, ev, keep, old = verified(name)
    require(np.array_equal(old["paths"], paths), "feature order")
    manifest = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    spec = manifest["models"][name]
    cfg = read_json(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
    binding = read_json(ROOT / manifest["output_dir"] / f"{name}_binding.json")
    ck = ROOT / cfg["checkpoint"]
    require(sha(ck) == PLAN["models"][name]["checkpoint"] == BIND["files"][str(ck)], "weight")
    require(binding["taps"] == spec["taps"], "feature taps")
    net = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).to(device)
    taps = [Point(key, "fixed") for key in spec["taps"]]

    def clean(hashes):
        return np.stack([images[h] for h in hashes]).astype("float32")[:, None] / 255

    ref = shape(clean(src["train_hash"][keep]))
    cal = clean(src["cal_hash"])
    packs = []
    extra = []
    ids, roles = layout(ev)
    print(name, device, flush=True)
    for role in ["cal", *roles]:
        if role == "cal":
            a = cal
        elif role == "normal":
            a = normal
        elif role in P["supplementary"]:
            a = supplement(name, role, ev, normal)
        else:
            path = next(
                f
                for p in cfg["archives"]
                if (f := ROOT / p / name / role / "adv_images.npy").exists()
            )
            require(sha(path) == binding["cache_sha256"][role], path)
            a = np.load(path)
        require(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, role)
        x = torch.from_numpy(a)
        desc = shape(a)
        if role in P["supplementary"]:
            z, h = capture_block(net, taps, x, device, bank)
            extra.append(dict(logits=z, **{f"x{l}": v for l, v in enumerate(h)}))
        elif role in ("normal", "cal"):
            z, h = capture_block(net, taps, x, device, bank)
            refz = src["cal_logits"] if role == "cal" else old["logits"][roles[role]]
            require(np.allclose(z, refz, atol=1e-4), role)
            for j, value in enumerate(h):
                target = (
                    (src[f"cal{j}"] - bank[f"mean{j}"]) @ bank[f"proj{j}"]
                    if role == "cal"
                    else old[f"x{j}"][roles[role]]
                )
                require(np.allclose(value, target, atol=1e-4), role)
        packs.append(dict(shape=desc, **translated(net, taps, x, device, bank)))
        print(" ", role, len(a), flush=True)

    def merge(block):
        return {k: np.concatenate([p[k] for p in block]).astype(np.float32) for k in block[0]}

    file = OUT / f"{name}_views.npz"
    np.savez(file, **merge(packs), **merge(extra), ref=ref, ids=ids)
    meta = dict(
        sha256=sha(file),
        protocol=sha(CONFIG),
        source=P["source_checks"],
        checkpoint=sha(ck),
        supplement=TOKEN,
        taps=spec["taps"],
    )
    (OUT / f"{name}_views.json").write_text(json.dumps(meta, indent=2), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1, user_api="blas"):
        images, paths, normal = read_images()
        for key in sys.argv[1:] or MODELS:
            model(key, images, paths, normal, device)
