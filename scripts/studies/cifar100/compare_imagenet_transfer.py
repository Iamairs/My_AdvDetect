"""Verify and compare frozen CIFAR-100 scores before and after ImageNet transfer."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.utils.artifacts import sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.cifar100.evaluate_detectors import read_json, write_csv
from scripts.training.cifar100.train_imagenet_transfer import DEFAULT


METHODS = ("FS", "LID", "MD", "LR", "DoFA", "CSRD")
NAMES = {"resnet18": "ResNet18", "mobilenet_v3_large": "MobileNetV3-Large", "vgg19": "VGG19"}


def checked_run(detector_dir, classifier_dir):
    metadata = read_json(detector_dir / "metadata.json")
    if metadata["status"] != "evaluation_complete" or metadata.get("exploratory_subset"):
        raise ValueError(f"Expected complete detector data for {detector_dir}")
    inputs = read_json(detector_dir / "inputs.json")
    for name in ("splits", "summary"):
        if sha256_file(classifier_dir / f"{name}.json") != inputs[f"{name}_sha256"]:
            raise ValueError(f"Detector input hash differs: {classifier_dir / (name + '.json')}")
    with (detector_dir / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = {(r["model"], r["attack"], r["detector"]): r for r in csv.DictReader(handle)}
    return read_json(classifier_dir / "summary.json"), rows


def score_file(directory, name, condition):
    with np.load(directory / name / f"{condition}_scores.npz", allow_pickle=False) as handle:
        return {field: handle[field] for field in (*METHODS, "indices", "labels", "prediction")}


def auc_tpr(normal, positive, target_fpr):
    if not len(normal) or not len(positive):
        return None, None
    truth = np.r_[np.zeros(len(normal), dtype=int), np.ones(len(positive), dtype=int)]
    scores = np.r_[normal, positive]
    fpr, tpr, _ = roc_curve(truth, scores, drop_intermediate=False)
    return float(roc_auc_score(truth, scores)), float(tpr[fpr <= target_fpr].max())


def summary_table(label, groups):
    lines = [
        f"| {label} | AUROC（旧 → 新） | 5% 误报检出率（旧 → 新） | "
        "匹配底图的 AUROC（旧 → 新） | 匹配底图的 5% 误报检出率（旧 → 新） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    metrics = (("auroc_success", ".4f"), ("tpr_at_5pct", ".2%"),
               ("matched_auroc", ".4f"), ("matched_tpr_at_5pct", ".2%"))
    for name, rows in groups:
        entries = []
        for metric, precision in metrics:
            pair = []
            for version in ("old", "new"):
                values = [row[f"{version}_{metric}"] for row in rows]
                pair.append("—" if any(value is None for value in values) else format(np.mean(values), precision))
            entries.append(" → ".join(pair))
        lines.append(f"| {name} | {' | '.join(entries)} |")
    return lines


def write_report(output, classifiers, rows, models):
    lines = [
        "# CIFAR-100 ImageNet 迁移前后的检测对比", "",
        "旧权重从随机初始化训练 40 轮。新权重使用形状兼容的 ImageNet 参数初始化，最多训练 100 轮并按验证集早停。",
        "新旧实验共用数据划分及检测协议。分类器初始化与训练日程一起变化，结果衡量本次整体训练方案的差异。", "",
        "| 分类器 | 干净测试准确率（旧 → 新） | 新训练轮数 | 新权重所选轮次 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for model in models:
        old, new = classifiers[0][model]["classifier"], classifiers[1][model]["classifier"]
        lines.append(f"| {NAMES[model]} | {old['test_accuracy']:.2%} → {new['test_accuracy']:.2%} | "
                     f"{new.get('trained_epochs', len(new['epochs']))} | {new['best_epoch']} |")
    lines.extend(["", "AUROC 和 5% FPR 检出率以全部正常测试图和成功攻击图计算。"
                  "表中检出率取测试 ROC 上误报率不超过 5% 的最高值。CSV 也保留独立正常校准得到的固定阈值结果，"
                  "以及新旧权重共同判对、且攻击共同成功的配对对照。匹配列用同一批原图计算，每种攻击分别确定配对样本。"])
    lines.extend(["", "## 六种检测器的九组等权平均", ""])
    lines.extend(summary_table("检测器", [
        (method, [row for row in rows if row["detector"] == method]) for method in METHODS
    ]))
    lines.extend(["", "## CSRD 在各分类器上的三攻击等权平均", ""])
    lines.extend(summary_table("分类器", [
        (NAMES[model], [row for row in rows if row["model"] == model and row["detector"] == "CSRD"])
        for model in models
    ]))
    for model in models:
        lines.extend(["", f"## {NAMES[model]}", "",
                      "| 攻击 | 检测器 | AUROC（旧 → 新） | 5% 误报检出率（旧 → 新） |",
                      "| --- | --- | ---: | ---: |"])
        for r in (row for row in rows if row["model"] == model):
            lines.append(f"| {r['attack']} | {r['detector']} | {r['old_auroc_success']:.4f} → {r['new_auroc_success']:.4f} | "
                         f"{r['old_tpr_at_5pct']:.2%} → {r['new_tpr_at_5pct']:.2%} |")
    (output / "新旧权重检测对比.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(config, new_run, output):
    paths = (resolve_path(config["comparison"]["old_detector_run"]), new_run)
    sources = (resolve_path(config["comparison"]["old_classifier_run"]), resolve_path(config["paths"]["output"]))
    if read_json(sources[0] / "splits.json") != read_json(sources[1] / "splits.json"):
        raise ValueError("The compared classifiers used different CIFAR-100 splits")
    old, new = (load_config(path / "config.yaml") for path in paths)
    for key in ("evaluation", "features", "fs", "md", "lid", "lr", "dofa", "csrd", "attacks"):
        if old[key] != new[key]:
            raise ValueError(f"Comparison changes the detector or attack settings: {key}")
    stages = [checked_run(path, src) for path, src in zip(paths, sources, strict=True)]
    classifiers, archived = zip(*stages)
    target_fpr = config["evaluation"]["target_fpr"]
    rows = []
    for m in config["evaluation"]["models"]:
        normal = [score_file(path, m, "clean") for path in paths]
        for key in ("labels", "indices"):
            np.testing.assert_array_equal(normal[0][key], normal[1][key])
        y = normal[0]["labels"]
        if len(y) != 10000:
            raise ValueError("Incomplete official test set")
        correct = [n["prediction"] == y for n in normal]
        for i, stage in enumerate(classifiers):
            classifier = stage[m]["classifier"]
            audit = read_json(paths[i] / m / "audit.json")
            if (classifier["test_correct"] != int(correct[i].sum())
                    or sha256_file(Path(classifier["checkpoint"])) != classifier["checkpoint_sha256"]
                    or audit["checkpoint_sha256"] != classifier["checkpoint_sha256"]):
                raise ValueError(f"Detector run used a different classifier for {m}")
        for attack in config["attacks"]:
            changed = [score_file(path, m, attack) for path in paths]
            options = []
            for i, cache in enumerate(changed):
                for key in ("indices", "labels"):
                    np.testing.assert_array_equal(cache[key], normal[i][key])
                attack_run = classifiers[i][m]["attacks"][attack]
                manifest = read_json(Path(attack_run["path"]) / "manifest.json")
                if (manifest["status"] != "complete" or manifest["completed_samples"] != len(y)
                        or manifest["binding"]["classifier_sha256"] != classifiers[i][m]["classifier"]["checkpoint_sha256"]):
                    raise ValueError(f"Missing weight-bound attack samples for {m}/{attack}")
                options.append(manifest["binding"]["attack"])
            if options[0] != options[1]:
                raise ValueError(f"Attack parameter mismatch for {m}/{attack}")
            successful = [ok & (a["prediction"] != y) for ok, a in zip(correct, changed, strict=True)]
            matched_normal, matched_attack = correct[0] & correct[1], successful[0] & successful[1]
            for method in METHODS:
                row = {"model": m, "attack": attack, "detector": method,
                       "matched_clean": int(matched_normal.sum()), "matched_attack": int(matched_attack.sum())}
                for i, version in enumerate(("old", "new")):
                    clean, adv = normal[i][method], changed[i][method]
                    auc, tpr = auc_tpr(clean, adv[successful[i]], target_fpr)
                    all_auc, _ = auc_tpr(clean, adv, target_fpr)
                    match_auc, match_tpr = auc_tpr(clean[matched_normal], adv[matched_attack], target_fpr)
                    r = archived[i][m, attack, method]
                    np.testing.assert_allclose((auc, all_auc), (float(r["auroc_successful_only"]),
                                               float(r["auroc_all_generated"])), rtol=0, atol=1e-12)
                    row.update({f"{version}_clean_accuracy": classifiers[i][m]["classifier"]["test_accuracy"],
                                f"{version}_success_count": int(successful[i].sum()),
                                f"{version}_auroc_success": auc, f"{version}_auroc_all_outputs": all_auc,
                                f"{version}_tpr_at_5pct": tpr, f"{version}_matched_auroc": match_auc,
                                f"{version}_matched_tpr_at_5pct": match_tpr,
                                f"{version}_calibrated_fpr": float(r["clean_fpr"]),
                                f"{version}_calibrated_tpr": float(r["tpr_on_successful_attacks"])})
                row["delta_auroc"] = row["new_auroc_success"] - row["old_auroc_success"]
                row["delta_tpr_at_5pct"] = row["new_tpr_at_5pct"] - row["old_tpr_at_5pct"]
                rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", rows)
    write_report(output, classifiers, rows, config["evaluation"]["models"])
    print(f"Verified {len(rows)} comparison groups in {output}", flush=True)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--new-detector-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compare(load_config(args.config), resolve_path(args.new_detector_run), resolve_path(args.output))


if __name__ == "__main__":
    main()
