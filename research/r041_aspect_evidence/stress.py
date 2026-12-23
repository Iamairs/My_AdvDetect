"""Frozen detector on unchanged clean EOC serials, ordinary transformations and prior archives."""

import sys
import json
import time
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from common import ROOT, HERE, P, CFG, MODELS, PLAN, BIND, OUT, require, sha, read_json, verified
from stress_inputs import T, eoc, transfer, transform
from prepare import (
    MstarClassifier,
    Point,
    capture_block,
    read_images,
    shape,
    supplement,
    translated,
)
from evidence import Library, view_scores
from response import changestats

STRESS = OUT / "controls"


def variations(name, cfg, binding, normal, ev, external, metadata):
    ids = np.arange(len(normal))
    sub = np.array(BIND["ids"])
    ang = ev["az"]
    yield "external", np.arange(len(external)), external, np.array([r["az"] for r in metadata])
    for k, cond in enumerate(T["conditions"]):
        if cond.startswith("matched_"):
            continue
        a = transform(normal, cond, T["rng"] + k)
        yield cond, ids, a, ang
    for amount in T["transfer_budgets"]:
        yield f"transfer_{amount}", sub, transfer(name, amount, normal), ang[sub]
    for role in T["primary_archives"]:
        if role in P["supplementary"]:
            a = supplement(name, role, ev, normal)
            i = sub
        else:
            path = next(
                f
                for p in cfg["archives"]
                if (f := ROOT / p / name / role / "adv_images.npy").exists()
            )
            require(sha(path) == binding["cache_sha256"][role], role)
            a = np.load(path)
            i = ids
        if role in ("fgsm_4_255", "cw"):
            cond = "matched_cw" if role == "cw" else "matched_sign"
            yield cond, i, transform(normal[i], cond, T["rng"], a), ang[i]
        for cond in T["postprocess"]:
            yield f"{cond}_{role}", i, transform(a, cond, T["rng"]), ang[i]


def score_block(images, angle, net, taps, device, bank, lib, src, calibration, scales):
    require(images.min() >= 0 and images.max() <= 1 and np.isfinite(images).all(), "image")
    x = torch.from_numpy(np.ascontiguousarray(images))
    logits, h = capture_block(net, taps, x, device, bank)
    t = translated(net, taps, x, device, bank)
    pred = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    g = shape(images)
    first, like, _ = lib.angle_estimate(g)
    mode = np.argmax(like, axis=1) * CFG["grid"]
    scores = lib.score(h, pred, angle)
    scores = dict(
        original=scores["original"].min(1), estimated=lib.score(h, pred, mode)["original"].min(1)
    )
    scores.update(
        view_scores(h, logits, t["views"], [t[f"mean{l}"] for l in range(3)], t["spread"])
    )
    c = src["cal_logits"]
    m = len(c)
    ref = {k: np.r_[np.full(m, scales[k]), scores[k]] for k in ["original", "estimated"]}
    out = changestats(np.vstack([c, logits]), np.vstack([calibration, t["views"]]), m, ref)
    scores.update({k: v[m:] for k, v in out.items()})
    return dict(**scores, pred=pred[:, 0], mode=mode)


def run(name, device, normal, external, metadata):
    src, bank, ev, keep, old = verified(name)
    manifest = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    spec = manifest["models"][name]
    cfg = read_json(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
    binding = read_json(ROOT / manifest["output_dir"] / f"{name}_binding.json")
    ck = ROOT / cfg["checkpoint"]
    require(sha(ck) == PLAN["models"][name]["checkpoint"] == BIND["files"][str(ck)], "weight")
    net = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    taps = [Point(key, "fixed") for key in spec["taps"]]
    scores = read_json(OUT / f"{name}_scores.json")
    with np.load(OUT / f"{name}_views.npz") as v:
        cal = v["views"][: len(src["cal_logits"])]
        lib = Library(bank, v["ref"])
    inputs = (net, taps, device, bank, lib, src, cal, scores["scaling"])
    n = T["inference_chunk"]
    probe = score_block(normal[:n], ev["az"][:n], *inputs)
    with np.load(OUT / f"{name}_scores.npz") as previous:
        for k in ["original", "estimated", "view", "view_late", "view_logits"]:
            require(np.allclose(probe[k], previous[k][:n], atol=1e-5, rtol=1e-5), k)
    print(name, "clean checks passed", flush=True)
    folder = STRESS / name
    folder.mkdir(parents=True, exist_ok=True)
    for tag, ids, images, az in variations(name, cfg, binding, normal, ev, external, metadata):
        path = folder / f"{tag}.npz"
        fingerprint = {
            p.name: sha(p)
            for p in [
                HERE / "stress.py",
                HERE / "stress_inputs.py",
                HERE / "response.py",
                HERE / "response.yaml",
                HERE / "extension.yaml",
                HERE / "evidence.py",
                HERE / "prepare.py",
                HERE / "protocol.yaml",
                OUT / f"{name}_scores.json",
                OUT / "unseen_serials.json",
            ]
        }
        marker = path.with_suffix(".json")
        if path.exists() and marker.exists():
            note = read_json(marker)
            if note["binding"] == fingerprint and note["sha256"] == sha(path):
                print("verified", name, tag, flush=True)
                continue
        start = time.monotonic()
        steps = []
        for j in range(0, len(ids), n):
            steps.append(score_block(images[j : j + n], az[j : j + n], *inputs))
        out = {k: np.concatenate([b[k] for b in steps]) for k in steps[0]}
        if tag != "external":
            delta = (images - normal[ids]).reshape(len(images), -1)
            out.update(l2=np.linalg.norm(delta, axis=1), linf=np.max(abs(delta), axis=1))
        np.savez(path, ids=ids, **out)
        duration = time.monotonic() - start
        marker.write_text(
            json.dumps(
                dict(binding=fingerprint, seconds=duration, sha256=sha(path)),
                indent=2,
                ensure_ascii=False,
            ),
            "utf8",
        )
        print(name, tag, len(ids), round(duration, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api="blas"):
        normal = read_images()[-1]
        meta, external = eoc()
        for name in sys.argv[1:] or MODELS:
            run(name, "cuda" if torch.cuda.is_available() else "cpu", normal, external, meta)
