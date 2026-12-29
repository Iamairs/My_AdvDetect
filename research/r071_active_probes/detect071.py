"""用六种已校准的检测器，分别判断一张 128×128 线性幅度图。"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from base071 import T, E, DEV, INFO, check, setup, checked_model, validate, paced, source_data
from stages071 import prepared, ensure_frozen
from score071 import original


def read_chip(filename):
    path = Path(filename)
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as im:
            check(im.mode == "L" and im.size == (128, 128), "输入应为 128×128 的 8 位灰度图")
            a = np.asarray(im)
    check(a.shape in ((128, 128), (1, 128, 128), (1, 1, 128, 128)), "只接收单张 128×128 幅度图")
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255
    else:
        check(np.issubdtype(a.dtype, np.floating), "数组须是 uint8 或取值在 [0,1] 的浮点数")
        check(np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1, "浮点数应当在 [0,1]")
    return np.array(a, dtype=np.float32, copy=True).reshape(1, 1, 128, 128)


@torch.no_grad()
def detect_one(x, detector, limits, pace):
    validate(x)
    check(len(x) == 1, "只能输入一张图")
    check(not detector.net.training and not any(m.training for m in detector.nets.values()), "推理模式")
    result = {}
    with paced(pace):
        u = torch.from_numpy(np.ascontiguousarray(x)).to(DEV)
        feat = original(detector.net, u)
        pred = int(feat["raw"].argmax(1).item())
    for m in E["primary"]:
        with paced(pace):
            value = float(getattr(detector, m)(u, feat)[m].item())
        check(np.isfinite(value), m)
        threshold = float(limits[m])
        result[m] = dict(score=value, threshold=threshold, alarm=value > threshold)
    return dict(prediction=INFO["classes"][pred], detectors=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", help="一张灰度 PNG 或单幅 NPY")
    parser.add_argument("--strict", action="store_true", help="指定预先校准的 1%% 误报目标，默认 5%%")
    args = parser.parse_args()
    x = read_chip(args.chip)
    seed = setup(T["seeds"][0])
    frozen = ensure_frozen(seed, evaluation=True)
    detector = prepared(checked_model(), seed)
    limits = frozen["limits"]["cal_strict" if args.strict else "cal_main"]
    outcome = detect_one(x, detector, limits, source_data().Pace())
    print(json.dumps(outcome, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
