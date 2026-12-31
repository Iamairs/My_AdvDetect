"""单张 128×128 MSTAR 线性幅度图的预检，使用固定的同图类内马氏距离。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

HERE = Path(__file__).resolve().parent


def default_folder():
    def read_output(filename):
        return yaml.safe_load((HERE/filename).read_text(encoding="utf-8"))["output"]
    return HERE.parents[1] / read_output("protocol.yaml") / read_output("validation.yaml")


def chip(filename, side=128, grid=255):
    file = Path(filename)
    if file.suffix.lower() == ".npy":
        x = np.load(file, allow_pickle=False)
    else:
        with Image.open(file) as im:
            if im.mode != "L" or im.size != (side, side) or im.format != "PNG":
                raise ValueError("只接受单通道 8 位原尺寸 PNG 或 NPY 幅度图。")
            x = np.asarray(im)
    if x.shape not in ((side, side), (1, side, side), (1, 1, side, side)):
        raise ValueError("请提供一张 128×128 单通道幅度图。")
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / grid
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("图像必须是 uint8 或 [0, 1] 范围内的浮点数。")
    return np.array(x, dtype=np.float32, copy=True).reshape(1, 1, side, side)


class Detector:
    def __init__(self, folder=None, device="cpu"):
        folder = Path(folder) if folder else default_folder()
        self.meta = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        model = folder / "detector.pt"
        if hashlib.sha256(model.read_bytes()).hexdigest() != self.meta["sha"]:
            raise ValueError("模型与记录不相符。")
        with model.open("rb") as f:
            self.net = torch.jit.load(f, map_location=self.device).eval()

    @torch.inference_mode()
    def detect(self, x):
        side = self.meta["side"]
        if x.shape != (1, 1, side, side) or x.dtype != np.float32 or not np.isfinite(x).all() or (
                x.min() < 0 or x.max() > 1):
            raise ValueError("需要形状为 (1,1,128,128) 的 float32 幅度图，取值范围为 [0, 1]。")
        with torch.jit.optimized_execution(False):
            s, y = self.net(torch.from_numpy(np.ascontiguousarray(x)).to(self.device))
        value, threshold = float(s.item()), self.meta["cut"]
        if not np.isfinite(value):
            raise ValueError("检测分数无效。")
        return dict(prediction=self.meta["classes"][y[0, 0].item()], score=value, threshold=threshold,
                    alarm=value > threshold, changed_views=int((y[0, 1:] != y[0, 0]).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--folder", type=Path, default=default_folder())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    detector = Detector(args.folder, args.device)
    print(json.dumps(detector.detect(chip(args.input, detector.meta["side"], detector.meta["grid"])),
                     ensure_ascii=False, indent=2, allow_nan=False))
