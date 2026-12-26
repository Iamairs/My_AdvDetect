"""Apply a fixed pair to archived example sets originally evaluated for different backbones."""

import hashlib

import numpy as np
import torch
import yaml

from images055 import Images
from source055 import HERE, OUT, TAGS, R, digest, read, require, arrays, verified
from validate055 import read_result, fpath, V

T = yaml.safe_load((HERE / "transfer.yaml").read_text(encoding="utf-8"))
M, B = V["main_pair"]


def binding(source, tag):
    return dict(
        source=source,
        tag=tag,
        version=digest(HERE / "transfer055.py"),
        settings=digest(HERE / "transfer.yaml"),
        weights=V["weights"],
        source_record=digest(fpath(source, tag).with_suffix(".json")),
    )


def pair(source, tag):
    # Read common outputs where available; only infer a missing classifier.
    record = read_result(source, tag)
    if M in record and B in record:
        return record
    path = OUT / "transfer" / source / (tag + ".npz")
    meta = read(path.with_suffix(".json"))
    require(all(meta[k] == v for k, v in binding(source, tag).items()), "transfer file identity")
    extra = arrays(verified(path, meta["sha256"]))
    require(set(extra) == {k for k in (M, B) if k not in record}, "wrong logits")
    return {**record, **extra}


@torch.inference_mode()
def run():
    im = Images(M)
    nets = {net: im.data.classifier(net) for net in (M, B)}
    for net in nets:
        require(im.data.inventory(net)[1]["checkpoint_sha256"] == V["weights"][net], net)
        require(nets[net].classes == im.arc.meta["classes"], "different class order")
    for source in T["sources"]:
        im.model = source
        im.weight = V["weights"][source]
        for tag in TAGS:
            path = OUT / "transfer" / source / (tag + ".npz")
            a = read_result(source, tag)
            missing = [k for k in (M, B) if k not in a]
            if not missing or (path.exists() and path.with_suffix(".json").exists()):
                pair(source, tag)
                continue
            x, ctx = im.get(tag, "held")
            for key in ("ids", "label", "scene", "fold"):
                require(np.array_equal(ctx[key], a[key]), key)
            images = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
            require(
                images == read(fpath(source, tag).with_suffix(".json"))["images"], "changed inputs"
            )
            values = {k: [] for k in missing}
            for v in torch.from_numpy(x).split(R["batch"]):
                im.step()
                batch = v.to(im.data.DEV)
                for k in missing:
                    values[k].append(nets[k](batch).cpu())
                im.pause()
            output = {k: torch.cat(v).numpy() for k, v in values.items()}
            require(
                all(np.isfinite(z).all() and z.shape == a[source].shape for z in output.values()),
                tag,
            )
            im.data.store_pack(
                path, output, dict(**binding(source, tag), images=images, peak_C=im.pace.maximum)
            )
            print(source, tag, missing, im.pace.maximum, flush=True)


if __name__ == "__main__":
    run()
