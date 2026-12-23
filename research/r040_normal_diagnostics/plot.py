"""Plot paired diagnostics from the exported tables, without re-running inference."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from assets import OUT, CFG


def plot():
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "font.size": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#98a6b3",
            "text.color": "#172e45",
            "xtick.color": "#46576a",
            "ytick.color": "#46576a",
        }
    )
    navy, red, green = "#235688", "#bf502f", "#008376"
    d = pd.read_csv(OUT / "domain.csv").set_index(["group", "model"])
    s = pd.read_csv(OUT / "summary.csv").set_index(["cal", "method"])
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.90, bottom=0.115, wspace=0.29, hspace=0.56)
    for ax, title in zip(
        axs.flat,
        [
            "a   同类、近方位正常图的分数变化（15° 减 17°）",
            "b   不同层组合的跨俯角误报和小扰动检出",
            "c   已校准后出现方位偏差，正常图误报率（%）",
            "d   按偏差重新校准后，成功攻击检出率（%）",
        ],
    ):
        ax.set_title(title, loc="left", fontsize=12, pad=14, fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e8eef4")
    ax = axs[0, 0]
    a = d.loc["target_matched"] - d.loc["source_matched"]
    labels = ["ResNet18", "MobileNetV1", "VGG19", "ViT-Tiny"]
    for j, (color, label) in enumerate(zip([green, navy, red], ["浅层", "中层", "深层"])):
        ax.bar(
            np.arange(4) + 0.23 * (j - 1),
            a.loc[list(["resnet18", "mobilenet_v1", "vgg19", "vit_tiny_patch16"]), f"layer{j}"],
            0.219,
            color=color,
            label=label,
        )
    ax.axhline(0, color="#8a9aaa", lw=0.8)
    ax.set_xticks(range(4), labels)
    ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=9)
    ax = axs[0, 1]
    methods = ["only_early", "drop_late", "original", "drop_early", "only_late"]
    for j, (cal, metric, color, label) in enumerate(
        [("source", "fpr", red, "17° 阈值 · 误报"), ("target", "tpr4", navy, "15° 阈值 · 检出")]
    ):
        bars = ax.bar(
            np.arange(5) + 0.18 * (2 * j - 1),
            [s.loc[(cal, key), metric] for key in methods],
            0.35,
            color=color,
            label=label,
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(range(5), ["浅", "浅 + 中", "三层", "中 + 深", "深"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("比例（%）")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper left")
    angles = sorted(CFG["bias_deg"])
    for ax, cal, metric, color, label in [
        (axs[1, 0], "locked", "fpr", red, "沿用准确方位下的 15° 阈值"),
        (axs[1, 1], "target", "tpr", navy, "全部预算"),
        (axs[1, 1], "target", "tpr4", green, "仅 4/255"),
    ]:
        y = [s.loc[(cal, "original" if not b else f"offset{b}"), metric] for b in angles]
        ax.plot(angles, y, "o-", color=color, ms=5, lw=2, label=label)
        ax.set_xticks([-60, -30, -15, 0, 15, 30, 60])
        ax.set_xlabel("方位系统偏差（°）")
    axs[1, 0].axhline(5, ls="--", color="#818e9c", lw=1, label="目标误报率 5%")
    axs[1, 0].set_ylim(0, 41)
    axs[1, 0].legend(frameon=False, loc="upper center", fontsize=9)
    axs[1, 1].set_ylim(53, 96)
    axs[1, 1].legend(frameon=False, loc="lower center", ncol=2, fontsize=9)
    fig.text(
        0.1,
        0.02,
        "MSTAR SOC 线性幅度版  /  四个分类器等权平均。图 b 的两项指标采用不同校准条件，不能视作同一阈值上的一对结果。",
        fontsize=9,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"机制诊断.{ext}", dpi=180)


if __name__ == "__main__":
    plot()
