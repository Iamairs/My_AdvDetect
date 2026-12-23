"""Regenerate only the missing pooled features. Never write to the thesis archive."""

import sys
import numpy as np
from PIL import Image
import torch
import yaml

from assets import CFG, ROOT, OUT, PLAN, read_json, require, sha, load

sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from advdetect.models.mstar import MstarClassifier
from research.r024_csrd_model_discovery.discover import Point, capture


def extract():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    old = ROOT / base["output_dir"]
    data = ROOT / CFG["data"]
    paths = {
        r["output"]: r
        for r in read_json(data / "conversion_manifest.json")["records"]
        if r["model_split"] == "test"
    }
    images = []
    for path, r in sorted(paths.items()):
        require(sha(data / path) == r["png_sha256"], path)
        with Image.open(data / path) as im:
            images.append(np.array(im.convert("RGB").convert("L")))
    normal = torch.tensor(np.stack(images)[:, None], dtype=torch.float32) / 255
    batch = CFG["batch"]
    OUT.mkdir(exist_ok=True, parents=True)
    for name, info in PLAN["models"].items():
        print(name, device, flush=True)
        _, frozen, ev = load(name)
        item = base["models"][name]
        cfg = read_json(ROOT / item["benchmark"] / item["stage"] / "evaluation_config.json")
        binding = read_json(old / f"{name}_binding.json")
        prev = np.load(old / "features" / f"{name}_features.npz")
        require(np.array_equal(prev["test_paths"], sorted(paths)), "order")
        require(np.allclose(prev["normal_angle"], ev["az"]), "azimuth")
        require(np.array_equal(prev["normal_y"], ev["label"]), "labels")
        ckpt = ROOT / cfg["checkpoint"]
        require(sha(ckpt) == info["checkpoint"] == binding["checkpoint_sha256"], "weights")
        require(binding["taps"] == item["taps"], "taps")
        net = MstarClassifier(torch.load(ckpt, map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False).to(device)
        taps = [Point(t, "fixed") for t in item["taps"]]
        packs = []
        for j, role in enumerate(ev["roles"]):
            if j == 0:
                batches = normal.split(batch)
            else:
                files = [ROOT / p / name / role / "adv_images.npy" for p in cfg["archives"]]
                path = next(f for f in files if f.exists())
                require(sha(path) == binding["cache_sha256"][role], path)
                imgs = np.load(path, mmap_mode="r")
                batches = (
                    torch.from_numpy(imgs[i : i + batch].copy()) for i in range(0, len(imgs), batch)
                )
            with torch.inference_mode():
                logits, x = capture(net, taps, batches, device)
            require(np.array_equal(logits.argmax(1), ev["predictions"][j]), role)
            coords = [
                (z.numpy() - frozen[f"mean{i}"]) @ frozen[f"proj{i}"] for i, z in enumerate(x)
            ]
            packs.append([logits, *coords])
            print(role, flush=True)
        np.savez(
            OUT / f"{name}_features.npz",
            freeze=CFG["freeze_hash"],
            paths=sorted(paths),
            **{k: np.vstack(z) for k, z in zip(["logits", "x0", "x1", "x2"], zip(*packs))},
        )
        del net


if __name__ == "__main__":
    extract()
