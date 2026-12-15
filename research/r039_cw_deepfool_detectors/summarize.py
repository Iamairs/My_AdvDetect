"""Validate the completed 72-condition comparison and write compact tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["resnet18", "vgg19", "mobilenet_v1", "vit_tiny_patch16"]
METHODS = ["CSRD", "FS", "LID", "MD", "LR", "DoFA", "MSP", "ED", "Aspect-Subspace"]
ATTACKS = ["cw", "deepfool"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(output):
    state = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    if state["status"] != "complete":
        raise ValueError("Comparison is not complete")
    with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["model"], r["attack"], r["method"]): r for r in rows}
    expected = {(model, attack, method) for model in MODELS for attack in ATTACKS for method in METHODS}
    if len(rows) != 72 or set(index) != expected:
        raise ValueError("Missing or duplicate result groups")
    binding = json.loads((output / "binding.json").read_text(encoding="utf-8"))
    source = Path(binding["config"]["attack_root"])
    if not source.is_absolute():
        source = ROOT / source
    archived = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    checks, leaders = [], []
    lines = ["# CW与DeepFool检测性能汇总", "",
             "四个分类器的攻击与九种检测方法评价全部完成，共72组。每组1,925张评价图；"
             "各方法使用同一500张独立正常图校准5%目标误报率。",
             "表中AUROC为全输出口径：全部正常评价图对全部攻击输出；检出率只看原图正确且攻击后错分的图。"
             "每个攻击列中红色为最高AUROC，蓝色为次高AUROC。实际正常误报率另列，不宣称完全相同。"]
    for model in MODELS:
        for method in METHODS:
            a, b = [index[model, attack, method] for attack in ATTACKS]
            for key in ("num_samples", "num_clean_correct", "threshold", "clean_fpr"):
                if a[key] != b[key]:
                    raise ValueError(f"Changed clean protocol {model}/{method}/{key}")
        for attack in ATTACKS:
            for key in ("num_samples", "num_clean_correct", "num_successful_attacks"):
                if len({index[model, attack, m][key] for m in METHODS}) != 1:
                    raise ValueError(f"Changed attack denominator {model}/{attack}/{key}")
            if int(index[model, attack, METHODS[0]]["num_samples"]) != 1925:
                raise ValueError("Unexpected evaluation size")
            for method in METHODS:
                row = index[model, attack, method]
                for key in ("auroc_all_generated", "tpr_on_successful_attacks", "clean_fpr"):
                    value = float(row[key])
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"Invalid metric {key}")
            reference = next(r for r in archived if r["model"] == model and r["attack"] == attack)
            aspect = index[model, attack, "Aspect-Subspace"]
            for key in ("auroc_all_generated", "tpr_on_successful_attacks", "clean_fpr", "threshold"):
                if not math.isclose(float(aspect[key]), reference[key], rel_tol=0, abs_tol=1e-12):
                    raise ValueError("Frozen aspect metrics changed")
            leader = max(METHODS, key=lambda m: float(index[model, attack, m]["auroc_all_generated"]))
            leaders.append(dict(model=model, attack=attack, method=leader,
                                auroc=float(index[model, attack, leader]["auroc_all_generated"])))
            checks.append(dict(model=model, attack=attack, detectors=9, n=1925))
        thresholds = json.loads((output / model / "thresholds.json").read_text(encoding="utf-8"))
        if any(c["calibration_size"] != 500 or c["target_fpr"] != .05 for c in thresholds.values()):
            raise ValueError("Wrong independent calibration protocol")
        lines += ["", f"## {model}", "",
                  "| 方法 | CW AUROC | CW检出率 | DeepFool AUROC | DeepFool检出率 | 正常误报率 |",
                  "|---|---:|---:|---:|---:|---:|"]
        ranks = {attack: sorted({float(index[model, attack, m]["auroc_all_generated"]) for m in METHODS}, reverse=True)
                 for attack in ATTACKS}
        for method in METHODS:
            fields = []
            for attack in ATTACKS:
                row = index[model, attack, method]
                auc = float(row["auroc_all_generated"])
                value = f"{auc:.4f}"
                if auc == ranks[attack][0]:
                    value = f'<span style="color:#c62828"><b>{value}</b></span>'
                elif auc == ranks[attack][1]:
                    value = f'<span style="color:#1565c0"><b>{value}</b></span>'
                fields += [value, f"{100*float(row['tpr_on_successful_attacks']):.2f}%"]
            fpr = 100*float(index[model, "cw", method]["clean_fpr"])
            lines.append(f"| {method} | " + " | ".join(fields) + f" | {fpr:.2f}% |")
    lines += ["", "## 统计口径与范围", "",
              "CW为固定c=1、1000步、lr=0.01、kappa=0的项目实现，未做c二分搜索；DeepFool为50步、overshoot=0.02。"
              "二者为普通L2分类攻击，此表不能证明自适应攻击鲁棒性。",
              "CSRD沿用旧线性版比较的GAP/PCA三阶段共同拟合；Aspect-Subspace是方位子空间方法。"
              "DoFA为既有MSTAR适配和缩减搜索预算，LID/DoFA沿用训练侧PGD拟合参数。",
              "metrics.csv同时保存仅攻击侧筛成功的AUROC和双方均筛选的AUROC，勿与本表全输出口径混用。"
              "恢复核验、正式评分批次的数值差异、固定阈值和逐批分数均保存在各模型子目录。"]
    (output / "检测性能汇总.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    audit = dict(status="verified", groups=72, model_attack_groups=checks, auroc_leaders=leaders,
                 metrics_sha256=digest(output / "metrics.csv"), summarizer_sha256=digest(Path(__file__)))
    (output / "completion_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/20261216_aspect_cw_deepfool_detectors")
    args = parser.parse_args()
    path = Path(args.root)
    summarize(path if path.is_absolute() else ROOT / path)
