"""Report actual joint bypass rates under independently frozen thresholds."""
from __future__ import annotations

import csv
import math

import numpy as np

from advdetect.evaluation.metrics import detection_metrics


def wilson(hits, total):
    if not total:
        return None, None
    z = 1.95996398454
    p = hits / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - radius, center + radius


def metrics(model, budget, method, ids, labels, normal, prediction, score, cal15, cal17):
    truth = labels[ids]
    clean_prediction = normal["predictions"][ids]
    clean_score = normal["scores"][ids]
    correct = clean_prediction == truth
    accepted = correct & (clean_score <= cal15["threshold"])
    joint = correct & (prediction != truth) & (score <= cal15["threshold"])
    result = detection_metrics(clean_score, score, clean_prediction, prediction, truth, cal15)
    low, high = wilson(int(joint.sum()), int(correct.sum()))
    return dict(
        model=model, budget_pixels=budget, method=method, n=len(ids),
        joint_bypass_n=int(joint.sum()),
        joint_bypass_rate=float(joint.sum() / correct.sum()) if correct.any() else None,
        joint_bypass_ci95_low=low, joint_bypass_ci95_high=high,
        originally_correct_accepted_n=int(accepted.sum()),
        joint_bypass_among_originally_accepted=float(joint[accepted].mean()) if accepted.any() else None,
        transfer17_clean_fpr=float((clean_score > cal17["threshold"]).mean()),
        transfer17_joint_bypass_rate=float((correct & (prediction != truth) &
                                           (score <= cal17["threshold"])).sum() / correct.sum()) if correct.any() else None,
        **result,
    )


def write_report(output, rows, final=False):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = output / "metrics.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in keys} for row in rows)
    temporary.replace(output / "metrics.csv")
    text = ["# 方位子空间自适应攻击结果", "",
            "攻击目标为分类错误且真实预测类别对应的分数不超过固定阈值。"
            "每类留出50张15°正常图独立校准，其余1,925张用于评价，正常误报按全部评价正常图计算。",
            "联合绕过率以原图分类正确的样本为分母。已正确且放行子集的绕过率另列在CSV。",
            "原17°阈值仅对同一候选作转移统计；本轮联合目标直接优化15°独立校准阈值。",
            "图像预算以[0,1]为尺度。原始方位角、分类器、训练参考库与PCA全部固定。",
            "", f"当前状态为{'全部完成' if final else '阶段结果'}。",
            "", "| 模型 | 预算 | 攻击 | 评价数 | 正常误报 | 分类攻击成功率 | 联合绕过率 | 成功攻击检出率 |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]

    def percent(value):
        return "—" if value is None else f"{100 * value:.2f}%"

    for row in rows:
        text.append(f"| {row['model']} | {row['budget_pixels']}/255 | {row['method']} | {row['n']} | "
                    + " | ".join(percent(row[key]) for key in (
                        "clean_fpr", "attack_success_rate_on_clean_correct",
                        "joint_bypass_rate", "tpr_on_successful_attacks")) + " |")
    text += ["", "joint50、joint100按既定预算累计保留所有真实成功见证。"
             "后续对固定顺序中最多48个仍未绕过样本，使用全部9个错误类别、200步和额外重启强化。"
             "强化子集不代表每个未绕过样本都完成了全部类别搜索。",
             "未绕过仅表示本轮有限计算预算内未找到见证。",
             "", "本测试使用曾用于研究探索的MSTAR数据池。新划分、阈值和攻击参数在本轮冻结，结果属于固定模型上的白盒压力测试。"]
    (output / "实验记录.md").write_text("\n".join(text) + "\n", encoding="utf-8")
