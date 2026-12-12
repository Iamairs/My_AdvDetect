"""Audit frozen CIFAR-10 scores and report standard and paired comparisons."""
from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.utils.config import load_config, resolve_path
from scripts.studies.cifar100.compare_imagenet_transfer import METHODS, NAMES, auc_tpr, checked_run, score_file
from scripts.studies.cifar100.evaluate_detectors import read_json, write_csv


def formatted(value, precision):
    return "—" if value is None else format(value, precision)


def means(rows, fields):
    averages = []
    for field in fields:
        values = [row[field] for row in rows]
        averages.append(float(np.mean(values)) if values and None not in values else None)
    return averages


def write_report(path, summary, rows, models, attacks, exploratory, prior_rows):
    lines = ["# CIFAR-10 检测结果", ""]
    if exploratory:
        lines.extend(["本次仅验证流程，使用缩小的数据划分和训练配置。", ""])
    lines.extend([
        "| 分类器 | 干净测试准确率 | 训练轮数 | 验证集所选轮次 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for model in models:
        stats = summary[model]["classifier"]
        lines.append(f"| {NAMES[model]} | {stats['test_accuracy']:.2%} | "
                     f"{stats['trained_epochs']} | {stats['best_epoch']} |")

    lines.extend(["", "## 攻击成功样本数", "",
                  "原图判对、处理后的图判错，计为成功。每个分类器和攻击的成功数独立统计。", "",
                  "| 分类器 | " + " | ".join(attack.upper() for attack in attacks) + " |",
                  "| --- |" + " ---: |" * len(attacks)])
    for model in models:
        counts = [f"{summary[model]['attacks'][attack]['successes']:,}" for attack in attacks]
        lines.append(f"| {NAMES[model]} | {' | '.join(counts)} |")
    lines.extend(["", "## 六种检测器的等权平均", "",
                  "| 检测器 | 成功样本 AUROC | 全部输出 AUROC | ROC 检出率（FPR≤5%） |",
                  "| --- | ---: | ---: | ---: |"])
    fields = ("auroc_success", "auroc_all_outputs", "tpr_at_5pct")
    for method in METHODS:
        auc, all_auc, roc_tpr = means([row for row in rows if row["detector"] == method], fields)
        lines.append(f"| {method} | {formatted(auc, '.4f')} | {formatted(all_auc, '.4f')} | "
                     f"{formatted(roc_tpr, '.2%')} |")

    lines.extend(["", "## 各分类器和攻击条件", "",
                  "主表的负样本为全部干净测试图。ROC 检出率取测试 ROC 上误报率不超过 5% 的最高检出率。"
                  "固定阈值由独立的干净校准图确定，并用于同一分类器和检测器的所有攻击条件。", "",
                  "CSV 还给出匹配样本结果。负样本取三个分类器共同判对的原图，正样本按攻击分别取三个分类器共同攻击成功的原图编号。"
                  "各分类器仍使用各自对应的攻击图。", ""])
    for model in models:
        lines.extend([f"### {NAMES[model]}", "",
                      "| 攻击 | 检测器 | 成功样本 AUROC | 全部输出 AUROC | ROC 检出率（FPR≤5%） | 固定阈值误报率 | 固定阈值检出率 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in (r for r in rows if r["model"] == model):
            cells = [formatted(row[key], spec) for key, spec in (
                ("auroc_success", ".4f"), ("auroc_all_outputs", ".4f"), ("tpr_at_5pct", ".2%"),
                ("calibrated_fpr", ".2%"), ("calibrated_tpr", ".2%"))]
            lines.append(f"| {row['attack'].upper()} | {row['detector']} | {' | '.join(cells)} |")
        lines.append("")

    lines.extend(["## CSRD 在相同原图上的比较", "",
                  "| 分类器 | 攻击 | 共同判对的干净图 | 共同成功的攻击图 | AUROC | ROC 检出率（FPR≤5%） |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in (r for r in rows if r["detector"] == "CSRD"):
        lines.append(f"| {NAMES[row['model']]} | {row['attack'].upper()} | "
                     f"{row['matched_clean_count']:,} | {row['matched_attack_count']:,} | "
                     f"{formatted(row['matched_auroc'], '.4f')} | {formatted(row['matched_tpr_at_5pct'], '.2%')} |")
    lines.append("")

    if prior_rows:
        lines.extend(["## 与 CIFAR-100 迁移版并排对照", "",
                      "每个检测器对两边共有的分类器和攻击条件等权平均。两个数据集的类别和测试图不同，表格描述各自的检测结果。", "",
                      "| 检测器 | CIFAR-10 AUROC | CIFAR-100 AUROC | CIFAR-10 ROC 检出率 | CIFAR-100 ROC 检出率 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for method in METHODS:
            matched = [r for r in rows if r["detector"] == method
                       and (r["model"], r["attack"], method) in prior_rows]
            if not matched:
                continue
            comparable = [prior_rows[r["model"], r["attack"], method] for r in matched]
            auc10, tpr10 = means(matched, ("auroc_success", "tpr_at_5pct"))
            auc100 = np.mean([float(r["new_auroc_success"]) for r in comparable])
            tpr100 = np.mean([float(r["new_tpr_at_5pct"]) for r in comparable])
            lines.append(f"| {method} | {formatted(auc10, '.4f')} | {auc100:.4f} | "
                         f"{formatted(tpr10, '.2%')} | {tpr100:.2%} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(config, detector_dir, output):
    classifier_dir = resolve_path(config["paths"]["output"])
    summary, archived = checked_run(detector_dir, classifier_dir)
    models, attacks = config["evaluation"]["models"], tuple(config["attacks"])
    exploratory = any(value for value in config.get("limits", {}).values())
    if set(archived) != set(product(models, attacks, METHODS)):
        raise ValueError("Incomplete set of classifier, attack and detector combinations")
    normal = {model: score_file(detector_dir, model, "clean") for model in models}
    test = normal[models[0]]
    labels = test["labels"]
    if not exploratory and (len(labels) != 10000 or len(np.unique(test["indices"])) != 10000):
        raise ValueError("Expected 10,000 distinct official test examples")
    correct = {}
    thresholds = {}
    for model, scores in normal.items():
        for field in ("labels", "indices"):
            np.testing.assert_array_equal(scores[field], test[field])
        correct[model] = scores["prediction"] == labels
        np.testing.assert_equal(np.count_nonzero(correct[model]), summary[model]["classifier"]["test_correct"])
        thresholds[model] = read_json(detector_dir / model / "thresholds.json")
    matched_clean = np.logical_and.reduce(list(correct.values()))
    rows = []
    target_fpr = config["evaluation"]["target_fpr"]
    for attack in attacks:
        changed = {model: score_file(detector_dir, model, attack) for model in models}
        success = {}
        for model, scores in changed.items():
            for field in ("labels", "indices"):
                np.testing.assert_array_equal(scores[field], test[field])
            success[model] = correct[model] & (scores["prediction"] != labels)
            np.testing.assert_equal(np.count_nonzero(success[model]), summary[model]["attacks"][attack]["successes"])
        matched_attack = np.logical_and.reduce(list(success.values()))
        for model, method in product(models, METHODS):
            clean, adv = normal[model][method], changed[model][method]
            positives = adv[success[model]]
            auc, tpr = auc_tpr(clean, positives, target_fpr)
            auc_all, _ = auc_tpr(clean, adv, target_fpr)
            match_auc, match_tpr = auc_tpr(clean[matched_clean], adv[matched_attack], target_fpr)
            threshold = thresholds[model][method]["threshold"]
            alarm = threshold if threshold is not None else np.inf
            fixed_fpr = float(np.mean(clean > alarm))
            fixed_tpr = float(np.mean(positives > alarm)) if len(positives) else None
            recorded = archived[model, attack, method]
            for key, value in (("auroc_successful_only", auc), ("auroc_all_generated", auc_all),
                               ("clean_fpr", fixed_fpr), ("tpr_on_successful_attacks", fixed_tpr)):
                if value is not None:
                    np.testing.assert_allclose(value, float(recorded[key]), rtol=0, atol=1e-12)
            rows.append(dict(model=model, attack=attack, detector=method, normal_count=len(clean),
                             successful_count=len(positives), auroc_success=auc, auroc_all_outputs=auc_all,
                             tpr_at_5pct=tpr, threshold=threshold, calibrated_fpr=fixed_fpr, calibrated_tpr=fixed_tpr,
                             matched_clean_count=int(matched_clean.sum()), matched_attack_count=int(matched_attack.sum()),
                             matched_auroc=match_auc, matched_tpr_at_5pct=match_tpr))

    prior_rows = {}
    prior = config.get("report", {}).get("cifar100_comparison")
    if not exploratory and prior and (prior_path := resolve_path(prior)).is_file():
        with prior_path.open(encoding="utf-8", newline="") as handle:
            prior_rows = {(r["model"], r["attack"], r["detector"]): r for r in csv.DictReader(handle)}
    if not exploratory and prior and set(archived) - set(prior_rows):
        print(f"Warning: CIFAR-100 comparison is missing conditions: {prior}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", rows)
    write_report(output / "检测结果.md", summary, rows, models, attacks, exploratory, prior_rows)
    print(f"Verified {len(rows)} detection comparisons in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--detector-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report(load_config(args.config), resolve_path(args.detector_run), resolve_path(args.output))


if __name__ == "__main__":
    main()
