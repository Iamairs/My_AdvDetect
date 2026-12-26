"""Extract DSS tracks for normal, matched random-noise and pre-existing adversarial inputs."""

import argparse
from functools import lru_cache
import math
import time

import numpy as np
import torch

from base056 import (
    P,
    ROOT,
    R,
    NET,
    TAGS,
    OUT,
    DEV,
    reader,
    classifier,
    check,
    validate,
    config,
    digest,
    hash_array,
    read,
    write,
    signed,
    paced,
)
from advdetect.detectors.baselines.dss import NORMS, DOMAINS, IMAGES, observe
from train056 import load_repair, WEIGHTS, META

E = config("evaluation.yaml")
I = P["inference"]
A = E["noise"]
ORDER = [
    "normal",
    "fgsm_8_255",
    "noise_8",
    "pgd_8_255",
    "autoattack_8_255",
    "cw",
    "noise_cw",
    "deepfool",
    "noise_deepfool",
    "external",
    "fgsm_4_255",
    "noise_4",
    "pgd_4_255",
    "autoattack_4_255",
    *A["additional"],
]
DSS_FILE = ROOT / "src/advdetect/detectors/baselines/dss.py"


def noise_group(tag):
    return "noise_" + (tag if tag in TAGS[-2:] else tag.split("_")[-2])


def l2_noise(x, length, rng):
    """Gaussian directions, matched to the realized L2 magnitude after image clipping."""
    out = np.empty_like(x)
    for start in range(0, len(x), R["batch"]):
        sl = slice(start, start + R["batch"])
        a = x[sl]
        g = rng.standard_normal(a.shape, dtype=np.float32)
        g /= np.linalg.norm(g.reshape(len(g), -1), axis=1)[:, None, None, None]
        needed = length[sl]

        def perturbed(r):
            return np.clip(a + g * r[:, None, None, None], 0, 1)

        def size(r):
            return np.linalg.norm((perturbed(r) - a).reshape(len(a), -1), axis=1)

        lo = np.zeros_like(needed)
        hi = np.maximum(2 * needed, 1e-5)
        for _ in range(10):
            short = size(hi) < needed
            if not short.any():
                break
            hi[short] *= 2
        for _ in range(A["bisection_steps"]):
            mid = (lo + hi) * 0.5
            short = size(mid) < needed
            lo = np.where(short, mid, lo)
            hi = np.where(short, hi, mid)
        out[sl] = perturbed(hi)
    diff = np.linalg.norm((out - x).reshape(len(x), -1), axis=1)
    error = float(abs(diff - length).max())
    check(error < A["absolute_tolerance"], ("noise norm", error))
    return out, error


def inputs(d, original, tag):
    noise = tag.startswith("noise_")
    group = tag.removeprefix("noise_")
    source = tag
    if tag in A["additional"] or (noise and group in ("8", "4")):
        source = "normal"
    elif noise:
        source = group
    meta = d.subset(NET, source)
    extra = {}
    if source == "external":
        x = d.external()
        meta["serial"] = np.array([r["serial"] for r in d.external_records()])
    elif source == "normal":
        x = original
    else:
        x = d.cached(NET, source, original)
        extra["source_pixels"] = hash_array(x)
    if noise:
        rng = np.random.default_rng(A["seed_" + group])
        if source == "normal":
            check(A["linf"] == "uniform", "Linf control")
            eps = int(group) / 255
            u = rng.uniform(-eps, eps, x.shape).astype(np.float32)
            x = (x + u).clip(0, 1)
            extra["eps"] = eps
        else:
            check(A["l2"] == "isotropic_gaussian", "L2 control")
            clean = original[meta["ids"]]
            length = np.linalg.norm((x - clean).reshape(len(x), -1), axis=1)
            x, extra["max_norm_error"] = l2_noise(clean, length, rng)
    elif tag in A["additional"]:
        opt = A["additional"][tag]
        if "gain" in opt:
            x = x * opt["gain"]
        else:
            g = np.random.default_rng(opt["seed"]).standard_normal(x.shape, dtype=np.float32)
            scale = opt["sigma"] * x if tag == "speckle" else opt["sigma_255"] / 255
            x = x + g * scale
        x = x.clip(0, 1)
    meta["archived_pred"] = meta.pop("pred")
    if tag not in TAGS:
        meta["success"] = np.zeros(len(x), bool)
    validate(x)
    check(len(x) == len(meta["ids"]), tag)
    return x, meta, extra


@lru_cache(maxsize=1)
def random_indices(n):
    """A fixed draw per image index and step, independent of the label or the attack."""
    k = math.ceil(n * P["mask_fraction"])
    out = np.empty((I["loops"], max(sum(P["normal_n"]), 3000), k), dtype=np.int32)
    rng = np.random.default_rng(E["disruption"]["random_seed"])
    for block in out:
        for row in block:
            row[:] = rng.choice(n, size=k, replace=False)
    return out


def random_plan(ids, x):
    indices = random_indices(math.prod(x.shape[1:]))[:, ids].astype(np.int64)
    j = torch.from_numpy(indices).to(x.device)

    def random_mask(step, images):
        return torch.ones_like(images).flatten(1).scatter_(1, j[step], 0.0).view_as(images)

    return random_mask


def binding(mode, tag):
    return dict(
        tag=tag,
        mode=mode,
        source=signed("train056.py", "capture056.py", "evaluation.yaml"),
        dss=digest(DSS_FILE),
        repair=digest(WEIGHTS),
        repair_record=digest(META),
        classifier=P["weight"],
        data=P["manifest"],
        context=reader().P["context"][NET],
        norms=list(NORMS),
        domains=list(DOMAINS),
        images=list(IMAGES),
    )


def path(mode, tag):
    return OUT / "tracks" / mode / (tag + ".npz")


def get(mode, tag):
    d = reader()
    file = path(mode, tag)
    return d.read_pack(file, binding(mode, tag))


def extract(net, repair, mode, x, ids, pace):
    outputs = {}
    for start in range(0, len(x), R["batch"]):
        sl = slice(start, start + R["batch"])
        with paced(pace):
            images = torch.from_numpy(np.asarray(x[sl]).copy()).to(DEV)
            random_mask = random_plan(ids[sl], images) if mode == "random" else None
            batch = observe(
                net,
                repair,
                images,
                loops=I["loops"],
                rate=P["mask_fraction"],
                mask_rule=mode,
                random_mask=random_mask,
            )
            for k, v in batch.items():
                outputs.setdefault(k, []).append(v.cpu().numpy())
        if start and start % (R["batch"] * 50) == 0:
            print(
                "processed", start + len(images), len(x), mode, "peak_C", pace.maximum, flush=True
            )
    return {k: np.concatenate(values) for k, values in outputs.items()}


def check_source(d):
    check(
        I["norms"] == list(NORMS) and I["domains"] == list(DOMAINS) and I["inputs"] == list(IMAGES),
        "feature order",
    )
    check(
        I["classifier"] == "current_argmax"
        and I["keep"] == "strictly_greater"
        and I["mask_threshold"] == "ceil_order_at_r",
        "mask settings",
    )
    n = d.subset(NET, "normal")
    check(np.array_equal(np.bincount(n["fold"]), P["normal_n"]), "normal split")
    for t, expected in zip(TAGS, P["historical_success"], strict=True):
        a = d.subset(NET, t)
        ids = a["ids"]
        check(len(np.unique(ids)) == len(ids) and a["success"].sum() == expected, t)
        for key in ("fold", "label", "scene"):
            check(np.array_equal(n[key][ids], a[key]), (t, key))
        ok = (n["pred"][ids] == a["label"]) & (a["pred"] != a["label"])
        check(np.all(~a["success"] | ok), t)
    cfg, b = d.inventory(NET)
    from common import BIND, SUP

    details = {}
    for t in TAGS[:6]:
        m = next(
            d.ROOT / base / NET / t / "manifest.json"
            for base in cfg["archives"]
            if (d.ROOT / base / NET / t / "adv_images.npy").exists()
        )
        doc = read(m)
        check(
            doc["checkpoint_sha256"] == P["weight"] and doc["adv_sha256"] == b["cache_sha256"][t], m
        )
        details[t] = dict(attack=doc["attack"], sha256=doc["adv_sha256"])
    for spec in BIND["config"]["attacks"]:
        details[spec["name"]] = dict(attack=spec, manifest=digest(SUP))
    return dict(
        model=NET,
        checkpoint=str(d.ROOT.joinpath(cfg["checkpoint"]).relative_to(ROOT)),
        weight=P["weight"],
        data=d.manifest()["dataset_version"],
        digest=P["manifest"],
        inputs=details,
        context=d.P["context"][NET],
        external=d.P["external_hash"],
        classes=d.manifest()["class_names"],
    )


def capture(modes, tags=None):
    d = reader()
    audit = check_source(d)
    write(OUT / "inputs.json", audit)
    net = classifier(d)
    repair = load_repair()
    original = d.clean("normal")
    validate(original)
    pace = d.Pace()
    for mode in modes:
        group = tags or (ORDER if mode == I["disrupt"] else E["disruption"]["tags"])
        for t in group:
            p = path(mode, t)
            if p.exists() and p.with_suffix(".json").exists():
                get(mode, t)
                print("verified", mode, t, flush=True)
                continue
            start = time.monotonic()
            rest = pace.rest
            x, meta, extra = inputs(d, original, t)
            fingerprint = hash_array(x)
            if mode != "signed":
                check(
                    fingerprint == read(path("signed", t).with_suffix(".json"))["pixels"],
                    "changed images",
                )
            pack = extract(net, repair, mode, x, meta["ids"], pace)
            check(all(np.isfinite(v).all() for v in pack.values()), ("nonfinite", t))
            check(pack["features"].shape == (len(x), I["loops"], 2, 2, 3), "trajectory")
            check(pack["holes"].min() >= math.ceil(P["mask_fraction"] * 128**2), "mask")
            check(np.all(np.diff(pack["coverage"], axis=1) >= 0), "coverage")
            pred = pack["initial"].argmax(1)
            changed = None
            if t in ["normal", "external", *TAGS]:
                changed = int((pred != meta["archived_pred"]).sum())
                if t not in TAGS[-2:]:
                    check(not changed, ("mismatched prediction", t, changed))
            if t in TAGS:
                meta["historical_success"] = meta["success"].copy()
                meta["success"] &= pred != meta["label"]
            score_time = time.monotonic() - start
            doc = dict(
                **binding(mode, t),
                **extra,
                n=len(x),
                pixels=fingerprint,
                changed=changed,
                peak_C=pace.maximum,
                rest=pace.rest - rest,
                seconds=score_time,
                min_holes=float(pack["holes"].min()),
                max_holes=float(pack["holes"].max()),
                success=int(meta["success"].sum()),
            )
            d.store_pack(p, {**meta, **pack, "pred": pred}, doc)
            print(
                mode,
                t,
                len(x),
                "changed",
                changed,
                "success",
                doc["success"],
                "holes",
                doc["min_holes"],
                doc["max_holes"],
                "elapsed %.1f thermal %.1f peak %d" % (score_time, pace.rest - rest, pace.maximum),
                flush=True,
            )
            del x, meta, pack


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="+", choices=["signed", "random", "fixed"])
    parser.add_argument("--tags", nargs="+", choices=ORDER)
    args = parser.parse_args()
    capture(args.mode, args.tags)
