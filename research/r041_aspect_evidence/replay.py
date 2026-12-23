"""Numerical audit of old near-boundary samples at the archive's original inference batch."""

import sys
import json
import yaml
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT, OUT, P, CFG, MODELS, SUP, PLAN, BIND, verified, read_json, require, sha
from prepare import read_images, supplement, MstarClassifier, Point, capture


def replay(name, normal, device):
    src, bank, ev, keep, old = verified(name)
    manifest = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    spec = manifest["models"][name]
    cfg = read_json(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
    ck = ROOT / cfg["checkpoint"]
    require(sha(ck) == PLAN["models"][name]["checkpoint"] == BIND["files"][str(ck)], "weight")
    net = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    taps = [Point(key, "fixed") for key in spec["taps"]]
    bs = BIND["config"]["score_batch_size"]
    arrays = []
    for role in P["supplementary"]:
        a = supplement(name, role, ev, normal)
        with torch.no_grad():
            logits, feats = capture(net, taps, torch.from_numpy(a).split(bs), device)
        orig = dict(np.load(SUP.parent / name / f"{role}_scores.npz"))
        require(np.array_equal(orig["ids"], BIND["ids"]), "paired images")
        q = logits.argmax(1)
        print(name, role, bs, "changes from archived", (orig["predictions"] != q).sum(), flush=True)
        require(np.array_equal(q, orig["predictions"]), "replay at original batch")
        h = [(z.numpy() - bank[f"mean{i}"]) @ bank[f"proj{i}"] for i, z in enumerate(feats)]
        arrays.append([logits, *h])
    file = OUT / f"{name}_legacy.npz"
    np.savez(file, **{k: np.vstack(z) for k, z in zip(["logits", "x0", "x1", "x2"], zip(*arrays))})
    (OUT / f"{name}_legacy.json").write_text(json.dumps(dict(batch=bs, sha256=sha(file))), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(BIND["config"]["cpu_threads"])
    with threadpool_limits(1, user_api="blas"):
        normal = read_images()[-1]
        for key in sys.argv[1:] or MODELS:
            replay(key, normal, "cuda" if torch.cuda.is_available() else "cpu")
