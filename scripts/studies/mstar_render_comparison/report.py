"""Render metrics with explicit AUROC denominators and calibration domains."""
from __future__ import annotations

import csv


def percent(value):
    return "—" if value in ("", None) else f"{100 * float(value):.2f}%"


def render_report(output):
    with (output / "offline_detection.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (output / "clean_detection.csv").open(encoding="utf-8", newline="") as stream:
        clean = [row for row in csv.DictReader(stream) if row["class_name"] == "ALL"]
    methods = [
        name for name in ["CSRD", "FS", "LID", "MD", "LR", "DoFA", "MSP", "ED",
                          "Aspect-Subspace", "Aspect-Distance"]
        if any(row["method"] == name and row["status"] == "complete" for row in rows)
    ]
    variants = {"linear": "线性", "sqrt": "平方根"}
    backbones = list(dict.fromkeys(row["backbone"] for row in rows))
    group_count = len({(row["backbone"], row["variant"]) for row in rows})
    title = ("MSTAR 线性与平方根映射的攻击及检测对比"
             if any(row["variant"] == "sqrt" for row in rows)
             else "MSTAR 线性灰度分类器的攻击与检测对比")
    text = [
        f"# {title}",
        "",
        f"{group_count} 组模型采用归档权重、128×128 单通道输入和相同 2,425 张测试图。"
        "扰动预算按各自灰度输入的 [0,1] 尺度定义。相同预算对应各自映射后的像素变化，"
        "不能解释为原始物理幅度扰动完全相同。",
        "",
        "PGD 使用 20 步、随机起点，步长为预算的四分之一。AutoAttack 使用 torchattacks 的 standard 组合，"
        "显式将 APGD、APGDT、FAB 设为 100 步，Square 保留 5,000 次查询上限。"
        "检测器配置沿用本轮正常图实验，独立的 200 张 17° 正常图用于 5% 目标误报校准，"
        "官方 15° 测试图不参与拟合或调参。",
        "",
        "LID、DoFA 的检测器拟合使用训练侧新生成的 PGD 样本，DoFA 的窗口选择使用独立开发侧 PGD 样本。"
        "DoFA 沿用项目已有的 MSTAR 适配，NSGA-II 种群为 8、迭代为 3 代，遮挡子样本数上限为 16。",
        "",
        "AUROC 全部列以全部正常测试图对全部攻击输出计算。AUROC 成功列以分类正确的正常测试图"
        "对原图正确、攻击后错分的样本计算。检出率固定阈值列使用独立校准阈值，"
        "检出率测试 FPR≤5% 列在分类正确的正常测试图上取 ROC 工作点，便于同等误报比较，"
        "属于测试集上的描述性统计。"
        "两种检出率均以攻击成功样本为分母。",
        "",
        "## 独立校准阈值在测试集上的实际误报",
        "",
        "| 模型 | 映射 | 检测器 | 正常测试误报率 |",
        "|---|---|---|---:|",
    ]
    text += [
        f"| {row['backbone']} | {variants[row['variant']]} | {row['method']} | {percent(row['test_fpr'])} |"
        for row in clean
    ]
    for backbone in backbones:
        for budget in (4, 8):
            for attack in ("fgsm", "pgd", "autoattack"):
                condition = f"{attack}_{budget}_255"
                text += [
                    "", f"## {backbone} · {attack} · {budget}/255", "",
                    "| 映射 | 检测器 | 成功攻击数 | AUROC 全部 | AUROC 成功 | 检出率固定阈值 | 检出率测试 FPR≤5% |",
                    "|---|---|---:|---:|---:|---:|---:|",
                ]
                for variant in variants:
                    if not any(row["backbone"] == backbone and row["variant"] == variant for row in rows):
                        continue
                    for method in methods:
                        row = next((row for row in rows if
                                    (row["backbone"], row["variant"], row["condition"], row["method"])
                                    == (backbone, variant, condition, method)), None)
                        if row is None or row["status"] != "complete":
                            text.append(f"| {variants[variant]} | {method} | 待测 | — | — | — | — |")
                            continue
                        values = [percent(row[key]) for key in (
                            "auroc_all_generated", "auroc_paper_protocol",
                            "tpr_on_successful_attacks", "tpr_at_empirical_test_fpr",
                        )]
                        text.append(f"| {variants[variant]} | {method} | {row['num_successful_attacks']} | "
                                    + " | ".join(values) + " |")
    if "Aspect-Subspace" in methods:
        text += ["", "方位方法使用切片对应的 Phoenix 头部 TargetAz，参考库只使用训练图，"
                 "按预测类别选择参考。层位、参考数量及局部方向参数沿用正常图阶段的固定配置。"]
    path = output / "对抗检测对比.md"
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path
