"""Freeze logits from existing normal/held images, with no attack generation or gradient calls."""

from pathlib import Path
import argparse
import hashlib
import time

import numpy as np
import torch
import yaml

from images055 import Images
from source055 import HERE, OUT, P, TAGS, R, require, digest, verified, arrays, read, write

V = yaml.safe_load((HERE / "validate.yaml").read_text("utf-8"))
ROOT_OUT = OUT / "validation"
ORD = V["ordinary"]
Q8 = ["q8_" + t for t in V["quantized"]]
TGT = ["normal", *TAGS, *ORD, *Q8]
FILESET = [
    "validate.yaml",
    "validate055.py",
    "path055.py",
    "path.yaml",
    "protocol.yaml",
    "images055.py",
    "source055.py",
    "screen055.py",
]


def signature():
    return {k: digest(HERE / k) for k in FILESET}


def fpath(name, tag):
    return ROOT_OUT / name / (tag + ".npz")


def read_result(name, tag):
    path = fpath(name, tag)
    meta = read(path.with_suffix(".json"))
    require(meta["model"] == name and meta["tag"] == tag and meta["source"] == signature(), path)
    require(
        meta["weight"] == V["weights"] and meta["dataset"] == P["manifest"],
        "classification identity",
    )
    return arrays(verified(path, meta["sha256"]))


def observations(im, tag):
    if tag in ("fit", "dev", "cal17"):
        return im.get(tag, "source")
    if tag == "cal":
        return im.get("normal", "calibration")
    if tag in V["control_seeds"]:
        x = im.normal
        s = P["stress"]
        noise = np.random.default_rng(V["control_seeds"][tag]).standard_normal(
            x.shape, dtype=np.float32
        )
        sigma = x * s["speckle"] if tag == "speckle" else s["gaussian_255"] / 255
        y = (x + sigma * noise).clip(0, 1)
        a = im.data.subset(im.model, "normal")
        a["archived_pred"] = a.pop("pred")
        sel = a["fold"] == P["folds"]["held"]
        return y[sel], {k: v[sel] for k, v in a.items()}
    x, ctx = im.get(tag, "held")
    if tag == "external":
        ctx["serial"] = np.array([r["serial"] for r in im.data.external_records()])[ctx["ids"]]
    return x, ctx


@torch.inference_mode()
def run(names):
    im = Images(names[0])
    data = im.data
    models = {}
    for name in dict.fromkeys([net for m in names for net in (m, *V["pairs"][m])]):
        require(data.inventory(name)[1]["checkpoint_sha256"] == V["weights"][name], name)
        models[name] = data.classifier(name)
    # Normal and stress data are shared. Compute their logits just once per invocation.
    shared = {}
    for model in names:
        im.model = model
        im.weight = V["weights"][model]
        im.pace = data.Pace()
        start = time.monotonic()
        nets = [model, *V["pairs"][model]]
        require(all(models[m].classes == im.arc.meta["classes"] for m in nets), "class order")
        tags = ["fit", "cal17", "cal", "normal", *ORD, *TAGS, *Q8]
        for tag in tags:
            path = fpath(model, tag)
            if path.exists() and path.with_suffix(".json").exists():
                read_result(model, tag)
                continue
            x, ctx = observations(im, tag)
            source_hash = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
            require(np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1, tag)
            share = tag not in TAGS + Q8
            if share and tag in shared:
                token, all_scores = shared[tag]
                require(token == source_hash, "same normal pixels")
            else:
                batch = {key: [] for key in (models if share else nets)}
                for v in torch.from_numpy(x).split(R["batch"]):
                    im.step()
                    u = v.to(data.DEV)
                    for key in batch:
                        batch[key].append(models[key](u).cpu())
                    im.pause()
                all_scores = {k: torch.cat(items).numpy() for k, items in batch.items()}
                if share:
                    shared[tag] = (source_hash, all_scores)
            scores = {k: all_scores[k] for k in nets}
            pred = scores[model].argmax(1)
            require(all(np.isfinite(v).all() for v in scores.values()), "logits")
            if tag in TAGS + ["normal", "external", "cal"]:
                changed = int((pred != ctx["archived_pred"]).sum())
                if tag not in ("cw", "deepfool"):
                    require(not changed, (model, tag, changed))
            else:
                changed = None
            if tag in TAGS:
                ctx["historical_success"] = ctx["success"].copy()
                ctx["success"] &= pred != ctx["label"]
                require(
                    np.all(ctx["archived_pred"][ctx["success"]] == pred[ctx["success"]]),
                    "changed winner",
                )
            elif tag in Q8:
                ctx["success"] = pred != ctx["label"]
            elif "success" in ctx:
                ctx["success"] = np.zeros(len(pred), dtype=bool)
            pack = {**ctx, **scores, "pred": pred}
            item = dict(
                tag=tag,
                model=model,
                weight=V["weights"],
                source=signature(),
                n=len(x),
                dataset=P["manifest"],
                images=source_hash,
                peak_C=im.pace.maximum,
                changed=changed,
            )
            data.store_pack(path, pack, item)
            print(
                model,
                tag,
                len(x),
                "changed",
                changed,
                "peak",
                im.pace.maximum,
                round(time.monotonic() - start, 1),
                flush=True,
            )
        print("finished", model, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="+", choices=list(V["pairs"]))
    run(parser.parse_args().model)
