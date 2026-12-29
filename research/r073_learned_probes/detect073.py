"""用已冻结的反射检测器测一张 MSTAR 线性幅度图。"""

import argparse
import json
from pathlib import Path

from single073 import Detector, OPTIONS, RULES, b
from detect071 import read_chip


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("chip", type=Path, help="128×128 灰度图或单张 NPY，项目内路径从项目根目录解析")
    parse.add_argument(
        "--method", choices=OPTIONS, default="sensor_score_joint", help="默认联合十类得分与反射响应"
    )
    parse.add_argument("--rule", choices=list(RULES), default="fixed", help="默认 15° 校准，目标误报率 5%%")
    args = parse.parse_args()
    path = b.ROOT / args.chip
    image = read_chip(path)[0]
    model = Detector(method=args.method, rule=args.rule)
    info = model(image)
    info["prediction_label"] = b.INFO["classes"][info["prediction"]]
    info["after_label"] = b.INFO["classes"][info["after"]]
    info["rule"] = args.rule
    print(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
