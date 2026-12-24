"""Extract five-view statistics from the archived CIFAR-10 benchmark. No model updates."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import yaml
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from advdetect.models import load_classifier
from advdetect.datasets.cifar import build_data
from advdetect.utils.artifacts import sha256_file
from scripts.studies.cifar100.evaluate_detectors import read_cache, native_images, read_json

C = yaml.safe_load((HERE / "config.yaml").read_text("utf8"))
DEST = ROOT / C["output"]
BENCH = ROOT / C["benchmark"]
CFG = yaml.safe_load((BENCH / "config.yaml").read_text("utf8"))
BASE = ROOT / CFG["paths"]["output"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def move(x, pixels):
    if not pixels:
        return x
    return F.pad(x, (pixels, 0, 0, 0), mode="reflect")[:, :, :, : x.size(3)].contiguous()


class Measure:
    def __init__(self, model, layer):
        self.model = model

        def pool(_, args, out):
            self.h = out.mean((2, 3))

        self.handle = model.backbone.get_submodule(layer).register_forward_hook(pool)

    def capture(self, x):
        z = self.model(x)
        return self.h, z

    def fit(self, images):
        h = torch.cat([self.capture(x.to(C["device"]))[0].cpu() for x in images.split(C["batch"])])
        centered = h.double().numpy()
        centered -= centered.mean(0)
        v = np.linalg.svd(centered, full_matrices=False)[2][: C["rank"]].T
        self.proj = v / np.maximum((centered @ v).std(0), C["std_floor"])

    def batch(self, x):
        w = x.size(-1)
        p = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = [
            p[:, :, 1 + r : 1 + r + w, 1 + c : 1 + c + w].contiguous() for r, c in C["directions"]
        ]
        h, z = [
            torch.stack(t).cpu().numpy().astype(float)
            for t in zip(*(self.capture(v) for v in views))
        ]
        deep = (h[0] - h[1:].mean(0)) @ self.proj
        gap = z[0] - z[1:].mean(0)
        gap -= gap.mean(1, keepdims=True)
        pred = z.argmax(2)
        conflict = (pred[1:] != pred[0]).all(0) & (z[1:].mean(0).argmax(1) != pred[0])
        return dict(
            pred=pred[0],
            votes=pred.T,
            conflict=conflict,
            deep=(deep**2).mean(1),
            decision=(gap**2).sum(1),
            logits=z.transpose(1, 0, 2),
        )

    def extract(self, x, offset):
        result = [self.batch(move(z.to(C["device"]), offset)) for z in x.split(C["batch"])]
        return {k: np.concatenate([r[k] for r in result]) for k in result[0]}


@torch.inference_mode()
def run(name, data, manifest):
    t = time.monotonic()
    prior = read_json(BASE / "summary.json")[name]
    checkpoint = ROOT / CFG["paths"]["checkpoints"] / f"{name}.pt"
    digest = sha256_file(checkpoint)
    require(
        digest
        == prior["classifier"]["checkpoint_sha256"]
        == read_json(BENCH / name / "audit.json")["checkpoint_sha256"],
        name,
    )
    spec = dict(
        CFG["model"], arch=CFG["training"]["models"][name]["arch"], checkpoint=str(checkpoint)
    )
    model, _ = load_classifier({"model": spec}, torch.device(C["device"]))
    worker = Measure(model, C["models"][name])
    out = DEST / name
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(
        model=name,
        checkpoint=digest,
        config=sha256_file(HERE / "config.yaml"),
        code=sha256_file(Path(__file__)),
        split=sha256_file(BASE / "splits.json"),
        backbone=sha256_file(ROOT / "src/advdetect/models/backbones.py"),
        torch=str(torch.__version__),
    )

    def images(which, count=None):
        d = data[which]
        return native_images(d, np.arange(count or len(d)))

    worker.fit(images("fit", C["fit_count"]))
    np.save(out / "projection.npy", worker.proj)
    identity["projection"] = sha256_file(out / "projection.npy")
    x = images("test")
    y = np.array(data["test"].source.targets)
    clean_pred = np.load(BASE / name / "clean_predictions.int64.npy")
    require(
        sha256_file(BASE / name / "clean_predictions.int64.npy")
        == prior["classifier"]["clean_predictions_sha256"],
        name,
    )

    def evaluate(role, pixels, pred, source, shifts):
        for offset in shifts:
            file = out / f"{role}_{offset}.npz"
            marker = file.with_suffix(".json")
            binding = dict(**identity, role=role, offset=offset, source=source)
            if marker.exists() and file.exists():
                old = read_json(marker)
                if old["binding"] == binding and old["digest"] == sha256_file(file):
                    print(name, role, offset, "verified", flush=True)
                    continue
            result = worker.extract(pixels, offset)
            if pred is not None:
                result.update(archive=pred, y=y)
            np.savez(file, **result)
            marker.write_text(
                json.dumps(dict(binding=binding, digest=sha256_file(file)), indent=2), "utf8"
            )
            changes = int((result["pred"] != pred).sum()) if pred is not None else 0
            print(
                name,
                role,
                offset,
                "prediction differences",
                changes,
                "elapsed",
                round(time.monotonic() - t, 1),
                flush=True,
            )

    for role in ["selection", "calibration"]:
        evaluate(role, images(role), None, manifest["data_sha256"]["train"], [0])

    def condition(role):
        if role == "clean":
            return x, clean_pred, manifest["data_sha256"]["test"]
        arr, pred, path, _ = read_cache(
            prior["attacks"][role], digest, manifest, role, y, np.arange(len(y)), clean_pred
        )
        adv = torch.from_numpy(arr.copy())
        attack = read_json(Path(path) / "manifest.json")["binding"]["attack"]
        require(
            abs(attack["epsilon"] * 255 - C["epsilon_pixels"]) < 1e-6
            and bool(
                adv.min() >= 0
                and adv.max() <= 1
                and (adv - x).abs().max() <= attack["epsilon"] + 1e-6
            ),
            role,
        )
        return adv, pred, sha256_file(Path(path) / "adv_images.float32.bin")

    for role in ["clean", *C["attacks"]]:
        evaluate(role, *condition(role), C["right_pixels"])
    worker.handle.remove()


if __name__ == "__main__":
    torch.set_num_threads(C["threads"])
    with threadpool_limits(1, user_api="blas"):
        data, manifest = build_data(CFG)
        orig = read_json(BASE / "splits.json")
        require(
            sha256_file(BASE / "splits.json") == read_json(BENCH / "inputs.json")["splits_sha256"],
            "split",
        )
        require(manifest["data_sha256"] == orig["data_sha256"], "data")
        for role in data:
            require(manifest["splits"][role]["sha256"] == orig["splits"][role]["sha256"], role)
        for name in sys.argv[1:] or C["models"]:
            run(name, data, manifest)
