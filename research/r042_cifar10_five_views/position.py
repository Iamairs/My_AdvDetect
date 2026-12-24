"""Blinded sheets of regular test images for approximate object position labels."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from torchvision.datasets import CIFAR10
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "position.yaml").read_text("utf8"))
DST = ROOT / yaml.safe_load((HERE / "config.yaml").read_text("utf8"))["output"] / "position"


def sample(labels):
    rng = np.random.default_rng(P["seed"])
    ids = np.concatenate(
        [
            rng.choice(np.flatnonzero(labels == k), P["per_class"], replace=False)
            for k in np.unique(labels)
        ]
    )
    return rng.permutation(ids)


def grouped(labels):
    ids = sample(labels)
    marks = "".join((DST / "positions.txt").read_text("utf8").split())
    if len(marks) != len(ids) or set(marks) - set("COU"):
        raise ValueError("incomplete positions")
    result = np.full(len(labels), "-")
    result[ids] = list(marks)
    return result


if __name__ == "__main__":
    data = CIFAR10(str(ROOT / "data"), train=False, download=False)
    ids = sample(np.array(data.targets))
    DST.mkdir(parents=True, exist_ok=True)
    t, w, h = P["tile"], P["columns"], P["rows"]
    for i, offset in enumerate(range(0, len(ids), w * h)):
        sheet = Image.new("RGB", (w * (t + 4), h * (t + 4)), "#182428")
        for j, k in enumerate(ids[offset : offset + w * h]):
            tile = Image.fromarray(data.data[k]).resize((t, t), Image.Resampling.BICUBIC)
            draw = ImageDraw.Draw(tile)
            radius = round(P["half_width_pixels"] * t / 32)
            for x in [-1, 1]:
                for y in [-1, 1]:
                    a, b = t // 2 + radius * x, t // 2 + radius * y
                    draw.line([(a - 3 * x, b), (a, b), (a, b - 3 * y)], fill="#ff18c6")
            sheet.paste(tile, ((j % w) * (t + 4), (j // w) * (t + 4)))
        sheet.save(DST / f"{i}.png")
