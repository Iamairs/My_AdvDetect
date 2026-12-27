"""Two read-only encoders, one image. Store final spatial embeddings and the unmodified heads."""
import sys
import time

import numpy as np
import torch

from data058 import (
    P, ROOT, DEV, INFO, OUT, INPUTS, KEYS, config, source, load, design, path, check, digest, read,
    signature, write, hash_array, load_group, checked_model, paced, validate,
)
from advdetect.models.mstar import MstarClassifier

V = config("views.yaml")
OLD = ROOT / V["old"]
for name, sha in V["bind"].items():
    check(digest(OLD / name) == sha, name)
sys.path.insert(0, str(OLD))
import path055 as prior


def second():
    ck = ROOT / V["checkpoint"]
    check(digest(ck) == source().archive.inventory(V["auxiliary"])[1]["checkpoint_sha256"] ==
          V["weight"], "auxiliary checkpoint")
    model = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    check(model.classes == INFO["classes"] and model.architecture == "mobilenet_v1_gray_mstar", "classes")
    return model.eval().requires_grad_(False).to(DEV)


@torch.inference_mode()
def pair(net, aux, x):
    check(not net.training and not aux.training and not x.requires_grad, "offline only")
    z, maps = net.forward_with_stages(x)
    h = aux.normalize(x)
    for block in list(aux.backbone.children())[:-3]:
        h = block(h)
    b = aux.backbone[-1](aux.backbone[-2](aux.backbone[-3](h)))
    views = {}
    for name, width, tokens in zip(V["roles"], V["widths"], (maps[-1], h), strict=True):
        check(tokens.shape[1:] == (width, V["grid"], V["grid"]), name)
        views[name] = tokens.flatten(2).transpose(1, 2).contiguous()
    return dict(z=z, aux=b, **views)


def extract(net, aux, images, pace):
    validate(images)
    by_key = {}
    for start in range(0, len(images), P["batch"]):
        sl = slice(start, start+P["batch"])
        with paced(pace):
            x = torch.from_numpy(np.array(images[sl])).to(DEV)
            out = pair(net, aux, x)
            if not start:
                check(torch.equal(aux(x), out["aux"]), "auxiliary forward")
            for k, v in out.items():
                by_key.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in by_key.items()}


def location(tag):
    return OUT / "views" / tag


def binding(tag):
    return dict(tag=tag, version=signature("views058.py", "views.yaml"), auxiliary=V["weight"],
                original=digest(path(tag).with_suffix(".json")))


def read_views(tag, idx=slice(None), spatial=True):
    root = location(tag)
    meta = read(root / "index.json")
    check(all(meta[k] == v for k, v in binding(tag).items()), tag)
    values = {}
    for name, sha in meta["files"].items():
        if not spatial and name in V["roles"]:
            continue
        f = root / (name+".npy")
        check(digest(f) == sha, f)
        values[name] = np.load(f, allow_pickle=False, mmap_mode="r")[idx]
    return values


def augment(data, spatial=True):
    for key, a in data.items():
        tag = "normal" if key == "cal" else key
        original = load(tag)
        order = np.argsort(original["ids"])
        check(np.unique(original["ids"]).size == len(order), tag)
        ids = order[np.searchsorted(original["ids"][order], a["ids"])]
        for f in KEYS:
            check(np.array_equal(original[f][ids], a[f]), (key, f))
        a.update(read_views(tag, ids, spatial))
    return data


def trainset(tag="fit", spatial=True):
    return {**load(tag), **read_views(tag, spatial=spatial)}


def main():
    d, net, aux = source(), checked_model(), second()
    normal, pace = d.clean("normal"), d.Pace()
    for tag in INPUTS:
        start = time.perf_counter()
        root = location(tag)
        root.mkdir(exist_ok=True, parents=True)
        meta = read(root/"index.json") if (root/"index.json").exists() else {}
        if not all(meta.get(k) == v for k, v in binding(tag).items()):
            x = d.clean(tag) if tag in P["source_counts"] else load_group(d, normal, tag)[0]
            check(hash_array(x) == read(path(tag).with_suffix(".json"))["pixels"], tag)
            values = extract(net, aux, x, pace)
            a = load(tag)
            check(np.array_equal(values.pop("z"), a["z"]), tag)
            del x
            check(np.allclose(values["teacher"].mean(1), a["deep"], atol=1e-5), tag)
            values["pool"] = values["context"].mean(1)
            files = {}
            for name, v in values.items():
                file = root / (name+".npy")
                check(np.isfinite(v).all(), name)
                np.save(file, v, allow_pickle=False)
                files[name] = digest(file)
            write(root/"index.json", {**binding(tag), "files": files, "n": len(a["z"])})
            del values
        print(tag, len(read_views(tag, spatial=False)["aux"]), round(time.perf_counter()-start, 2),
              "s", pace.maximum, flush=True)
    data = augment(design("screen"), spatial=False)
    print("ready", len(data["cal"]["aux"]), len(data["normal"]["aux"]))


if __name__ == "__main__":
    main()
