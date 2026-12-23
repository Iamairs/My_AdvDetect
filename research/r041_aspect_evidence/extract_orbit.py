"""Collect 13 correlated translations of the same query. Does not create new attacks."""

import json
import time
import sys
import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
import yaml
from common import ROOT, HERE, CFG, OUT, P, MODELS, PLAN, BIND, verified, require, sha, read_json
from prepare import MstarClassifier, Point, read_images, supplement, capture
from stress_inputs import T, eoc, transform
from orbit import SITES, OPTIONS, response

DEST = OUT / "orbit"


def variants(name, normal, extra, ev, binding, cfg):
    yield "normal", normal
    yield "external", extra
    for key in ("shift1", "gaussian4", "halfpixel"):
        yield key, transform(normal, key, T["rng"] + T["conditions"].index(key))
    for role in OPTIONS["roles"][1:]:
        if role in P["supplementary"]:
            a = supplement(name, role, ev, normal)
        else:
            path = next(
                f
                for p in cfg["archives"]
                if (f := ROOT / p / name / role / "adv_images.npy").exists()
            )
            require(sha(path) == binding["cache_sha256"][role], path)
            a = np.load(path)
        yield role, a
        if role in OPTIONS["shift_archive"]:
            yield "reflect_shift_" + role, transform(a, "reflect_shift", T["rng"])


def scan(net, taps, x, device, proj):
    # Same reflect padding as the original four translations. Split by location to make
    # the last partial batch identical for numerical comparisons.
    pad = max(max(abs(a), abs(b)) for a, b in SITES)
    h, w = x.shape[-2:]
    y = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    all_logits = []
    all_features = []
    for a, b in SITES:
        shifted = y[:, :, pad + a : pad + a + h, pad + b : pad + b + w].contiguous()
        logits, features = capture(net, taps, shifted.split(P["batch"]), device)
        all_logits.append(logits)
        all_features.append(features[0].numpy())
    return response(np.stack(all_features, axis=1), np.stack(all_logits, axis=1), proj)


def run(name, normal, external, device):
    src, bank, ev, keep, old = verified(name)
    manifest = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    model = manifest["models"][name]
    cfg = read_json(ROOT / model["benchmark"] / model["stage"] / "evaluation_config.json")
    binding = read_json(ROOT / manifest["output_dir"] / f"{name}_binding.json")
    ck = ROOT / cfg["checkpoint"]
    require(sha(ck) == PLAN["models"][name]["checkpoint"] == BIND["files"][str(ck)], "weight")
    net = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    taps = [Point(model["taps"][-1], "fixed")]
    folder = DEST / name
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        p.name: sha(p)
        for p in [
            HERE / "orbit.py",
            HERE / "orbit.yaml",
            HERE / "extract_orbit.py",
            HERE / "protocol.yaml",
            HERE / "response.yaml",
            HERE / "stress_inputs.py",
            HERE / "prepare.py",
            OUT / "unseen_serials.json",
            OUT / f"{name}_scores.json",
        ]
    }
    n = T["inference_chunk"]
    for tag, x in variants(name, normal, external, ev, binding, cfg):
        path = folder / f"{tag}.npz"
        marker = path.with_suffix(".json")
        if path.exists() and marker.exists():
            meta = read_json(marker)
            if meta["binding"] == fingerprint and meta["sha256"] == sha(path):
                print("verified", name, tag, flush=True)
                continue
        start = time.monotonic()
        with torch.inference_mode():
            chunks = [
                scan(net, taps, torch.from_numpy(x[j : j + n]), device, bank["proj2"])
                for j in range(0, len(x), n)
            ]
        out = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        if tag in OPTIONS["roles"]:
            if tag in ev["roles"]:
                require(
                    np.array_equal(
                        out["original"], ev["predictions"][list(ev["roles"]).index(tag)]
                    ),
                    tag,
                )
            if tag == "normal":
                reference = np.load(OUT / f"{name}_scores.npz")
                require(
                    np.allclose(
                        out["deep"][:, 0], reference["view_late"][: len(x)], rtol=3e-5, atol=1e-7
                    ),
                    tag,
                )
        else:
            oldfile = OUT / "controls" / name / f"{tag}.npz"
            if oldfile.exists():
                require(np.array_equal(out["original"], np.load(oldfile)["pred"]), tag)
        np.savez(path, **out)
        seconds = time.monotonic() - start
        marker.write_text(
            json.dumps(
                dict(sha256=sha(path), binding=fingerprint, seconds=seconds),
                ensure_ascii=False,
                indent=2,
            ),
            "utf8",
        )
        print(name, tag, len(x), round(seconds, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api="blas"):
        clean = read_images()[-1]
        meta, extra = eoc()
        for netname in sys.argv[1:] or MODELS:
            run(netname, clean, extra, "cuda" if torch.cuda.is_available() else "cpu")
