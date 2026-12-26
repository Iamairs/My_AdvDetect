"""Clean-only comparison of two SAR amplitude mappings. The second model only sees sqrt(x)."""

import argparse
import numpy as np
import torch
import yaml

from images055 import Images
from source055 import HERE, ROOT, R, TAGS, OUT, require, verified, read, digest, write

C = yaml.safe_load((HERE / "render.yaml").read_text("utf-8"))


def sqrt_classifier(images):
    from advdetect.models.mstar import MstarClassifier

    a = images.data.manifest()
    b = read(verified(ROOT / C["sqrt_manifest"], C["sqrt_hash"]))
    for k in ("class_names", "image_size", "decoder_layout", "resize", "display_bounds"):
        require(a[k] == b[k], k)
    require(
        a["gray_representation"] == "linear_amplitude"
        and b["gray_representation"] == "sqrt_amplitude",
        "domain",
    )
    for x, y in zip(a["records"], b["records"], strict=True):
        for k in ("source_sha256", "output", "model_split", "class"):
            require(x[k] == y[k], k)
    cfg = C["models"][images.model]
    ck = verified(ROOT / cfg["sqrt"], cfg["weight"])
    net = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    require(net.classes == a["class_names"], "sqrt class order")
    return net.eval().requires_grad_(False).to(images.data.DEV)


def pooled(net, x):
    b = net.backbone
    if hasattr(b, "layer4"):
        h = b.maxpool(b.relu(b.bn1(b.conv1(net.normalize(x)))))
        h = b.layer4(b.layer3(b.layer2(b.layer1(h))))
        v = b.avgpool(h).flatten(1)
        return b.fc(v), v
    h = b.avgpool(b.features(net.normalize(x)))
    return b.classifier(h.flatten(1)), h.mean((-2, -1))


def location(model, group, tag):
    return OUT / "render" / model / group / (tag + ".npz")


@torch.inference_mode()
def capture(model, group):
    images = Images(model)
    data = images.data
    ref = sqrt_classifier(images)
    primary = data.classifier(model)
    other = data.classifier(C["linear_comparator"])
    require(other.classes == primary.classes == ref.classes, "class order")
    tags = {
        "source": ["fit", "dev"],
        "screen": ["normal", "external", *TAGS],
        "calibration": ["normal"],
        "held": [
            "normal",
            "external",
            "gaussian4",
            "speckle",
            "brightness",
            *TAGS,
            "q8_cw",
            "q8_deepfool",
        ],
    }[group]
    audit = dict(
        model=model,
        group=group,
        weight=images.weight,
        sqrt=C["models"][model]["weight"],
        linear_aux=data.inventory(C["linear_comparator"])[1]["checkpoint_sha256"],
        manifest=data.P["manifest"],
        source={
            k: digest(HERE / k)
            for k in (
                "source055.py",
                "render055.py",
                "images055.py",
                "protocol.yaml",
                "render.yaml",
            )
        },
    )
    for tag in tags:
        path = location(model, group, tag)
        item = {**audit, "tag": tag}
        if path.exists() and path.with_suffix(".json").exists():
            data.read_pack(path, item)
            continue
        x, meta = images.get(tag, group)
        batches = []
        for v in torch.from_numpy(x).split(R["batch"]):
            images.step()
            v = v.to(data.DEV)
            z, f = pooled(primary, v)
            p, u = pooled(ref, torch.sqrt(v))
            lin = other(v)
            batches.append([b.cpu() for b in (z, f, p, u, lin)])
            images.pause()
        pack = {
            k: torch.cat(b).numpy()
            for k, b in zip(["z", "deep", "root_z", "root_deep", "linear_z"], zip(*batches))
        }
        pred = pack["z"].argmax(1)
        if group != "source" and (tag in TAGS or tag in ("normal", "external")):
            changed = int((pred != meta["archived_pred"]).sum())
            if tag not in ("cw", "deepfool"):
                require(not changed, tag)
            meta["success"] = meta["success"] & (pred != meta["label"])
        else:
            changed = None
        data.store_pack(
            path,
            dict(**pack, **meta, pred=pred),
            dict(**item, peak_C=images.pace.maximum, changed=changed),
        )
        print(
            model,
            group,
            tag,
            len(pred),
            "changed",
            changed,
            "peak",
            images.pace.maximum,
            flush=True,
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("model", choices=list(C["models"]))
    args.add_argument("group", nargs="+", choices=["source", *C["evaluations"]])
    args = args.parse_args()
    for g in args.group:
        capture(args.model, g)
