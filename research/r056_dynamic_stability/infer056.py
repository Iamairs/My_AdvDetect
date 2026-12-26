"""Offline one-image scoring. Only model artifacts and inputs.json are needed at inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from advdetect.detectors.baselines.dss import DSSMonitor, NORMS, observe
from advdetect.models.mstar import MstarClassifier
from base056 import P, R, TAGS, ROOT, OUT, NET, check, digest, signed, read, validate, config
from train056 import WEIGHTS, load_repair


DISTANCES = config("norms056.yaml")


class JointDistanceMonitor(torch.nn.Module):
    """One observation, concatenated L1 then L2. Keep the original inference model untouched."""

    def __init__(self, net, repair, cfg):
        super().__init__()
        self.net, self.repair = net, repair
        self.loops, self.rate = cfg["loops"], cfg["rate"]
        self.axes = [NORMS.index(k) for k in DISTANCES["order"]]
        hp = cfg["parameters"]
        self.intercept = hp["intercept"]
        for name in ("mean", "scale", "coefficient"):
            tensor = torch.as_tensor(hp[name], dtype=torch.float64)
            check(tensor.shape == (4 * len(self.axes) * self.loops,), name)
            check(torch.isfinite(tensor).all(), name)
            self.register_buffer(name, tensor)
        check(torch.all(self.scale > 0), "invalid feature scale")

    def decision(self, images):
        obs = observe(self.net, self.repair, images, loops=self.loops, rate=self.rate)
        x = torch.cat([obs["features"][..., i].flatten(1) for i in self.axes], 1).double()
        return ((x - self.mean) / self.scale) @ self.coefficient + self.intercept

    def score(self, images):
        return torch.sigmoid(self.decision(images))


def load(source="pooled", alpha=0.05, device="cpu", norm="l2"):
    check(source in {*TAGS, "pooled"}, "unknown detector")
    check(norm in DISTANCES["compare"], "unknown norm")
    torch.set_num_threads(R["threads"])
    cfg = read(OUT / "detectors" / norm / (source + ".json"))
    inventory = read(OUT / "inputs.json")
    ck = ROOT / Path(inventory["checkpoint"].replace(chr(92), "/"))
    check(digest(ck) == inventory["weight"] == cfg["weight"] == P["weight"], "classifier")
    check(cfg["model"] == NET == inventory["model"], "architecture")
    check(cfg["dataset"] == inventory["digest"] == P["manifest"], "dataset")
    check(digest(ROOT / "src/advdetect/models/mstar.py") == P["mstar_model_sha"], "classifier code")
    check(cfg["repair"] == digest(WEIGHTS), "inpainting model")
    check(cfg["mode"] == "signed" and cfg["source"] == source, "source")
    check(
        cfg["readout"]
        == signed("readout056.py", "report056.py", "evaluation.yaml", "norms056.yaml"),
        "head code",
    )
    check(cfg["implementation"] == digest(ROOT / "src/advdetect/detectors/baselines/dss.py"), "DSS")
    check(
        cfg["loops"] == P["inference"]["loops"]
        and cfg["rate"] == P["mask_fraction"]
        and cfg["norm"] == norm,
        "DSS settings",
    )
    key = str(float(alpha))
    check(key in cfg["threshold_log_odds"], "unknown calibration target")
    net = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    check(net.classes == inventory["classes"], "class order")
    repair = load_repair("cpu")
    if norm == DISTANCES["combined"]:
        monitor = JointDistanceMonitor(net, repair, cfg)
    else:
        monitor = DSSMonitor(
            net, repair, loops=cfg["loops"], rate=cfg["rate"], norm=norm, **cfg["parameters"]
        )
    return monitor.eval().requires_grad_(False).to(device), cfg["threshold_log_odds"][key]


def read_image(file):
    path = ROOT / Path(file)
    with Image.open(path) as im:
        check(
            im.format == "PNG" and im.mode == "L" and im.size == (128, 128),
            "expected an 8-bit linear-amplitude 128 x 128 grayscale PNG",
        )
        x = np.asarray(im, dtype=np.float32)[None, None] / 255
    validate(x)
    return torch.from_numpy(x)


def reference_input(x, batch_mode):
    """Match the CUDA kernel shape of a full evaluation batch using only the supplied image."""
    check(batch_mode in {"native", "reference"} and len(x) == 1, "invalid single-image call")
    if batch_mode == "native":
        return x
    return x.repeat(R["batch"], 1, 1, 1)


def infer(file, source, alpha, device, norm, batch_mode="reference"):
    monitor, cut = load(source, alpha, device, norm)
    x = reference_input(read_image(file).to(device), batch_mode)
    log_odds = monitor.decision(x)[:1]
    check(torch.isfinite(log_odds).all(), "nonfinite decision")
    return dict(
        source=source,
        norm=norm,
        alpha=alpha,
        device=device,
        computation_batch=len(x),
        log_odds=log_odds.item(),
        threshold_log_odds=cut,
        score=torch.sigmoid(log_odds).item(),
        alarm=bool(log_odds.item() > cut),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", help="path to a linear-amplitude chip, relative to project root")
    parser.add_argument("--source", choices=["pooled", *TAGS], default="pooled")
    parser.add_argument(
        "--batch-mode",
        choices=["reference", "native"],
        default="reference",
        help="repeat the input to reproduce the original batch shape, or compute in a batch of one",
    )
    parser.add_argument("--norm", choices=DISTANCES["compare"], default=P["inference"]["primary"])
    parser.add_argument(
        "--alpha", type=float, choices=config("evaluation.yaml")["project"]["fpr"], default=0.05
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            infer(args.png, args.source, args.alpha, args.device, args.norm, args.batch_mode),
            indent=2,
        )
    )
