"""Collect only the central feature vectors of 15-degree held-out vehicle serials."""

import sys
import json
import torch
import numpy as np
import yaml
from threadpoolctl import threadpool_limits
from common import OUT, ROOT, MODELS, PLAN, CFG, HERE, require, sha, read_json, verified
from stress_inputs import eoc
from prepare import MstarClassifier, Point, shape, capture_block

RULE = yaml.safe_load((HERE / "axis.yaml").read_text("utf8"))


def collect(name, images, device):
    check = OUT / "unseen_serials.json"
    require(sha(check) == RULE["unseen"], "external data order")
    spec = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))["models"][name]
    config = read_json(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
    ck = ROOT / config["checkpoint"]
    require(sha(ck) == PLAN["models"][name]["checkpoint"], "checkpoint hash")
    _, bank, _, _, _ = verified(name)
    net = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    taps = [Point(t, "fixed") for t in spec["taps"]]
    z, x = capture_block(net, taps, torch.from_numpy(images), device, bank)
    probe = OUT / "controls" / name / "external.npz"
    require(sha(probe) == read_json(probe.with_suffix(".json"))["sha256"], "external predictions")
    with np.load(probe) as old:
        require(np.array_equal(old["pred"], z.argmax(1)), name)
    path = OUT / f"{name}_external_features.npz"
    np.savez(path, logits=z, layout=shape(images), **{f"x{k}": q for k, q in enumerate(x)})
    meta = dict(
        sha256=sha(path),
        checkpoint=sha(ck),
        external=sha(check),
        taps=spec["taps"],
        probe=sha(probe),
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), "utf8")
    print(name, z.shape, "external order verified", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api="blas"):
        require(sha(OUT / "unseen_serials.json") == RULE["unseen"], "external metadata")
        _, images = eoc()
        for name in sys.argv[1:] or MODELS:
            collect(name, images, "cuda" if torch.cuda.is_available() else "cpu")
