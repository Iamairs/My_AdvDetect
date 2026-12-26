"""Publication figures from verified results. All chart rates use the same pre-set split."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

from base056 import OUT, check
from readout056 import REPORT, NORMS, PAPER, PROJECT

DEST = OUT / "figures"
INK = "#162C42"
NOTE = "#40586B"
GRID = "#D7E3EA"
SEA = "#006E68"
RUST = "#B54A22"
BLUE = "#265F9F"
GOLD = "#9A6700"
FIVE = PAPER["matched"]
KEY = NORMS["combined"]
ALPHA = PROJECT["fpr"][0]


def frame(folder, name):
    return pd.read_csv(REPORT / folder / (name + ".csv"), encoding="utf-8")


def pct_axis(ax):
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.tick_params(colors=NOTE, length=0, pad=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def setup_font():
    fonts = set(f.name for f in font_manager.fontManager.ttflist)
    font = next(x for x in ["Microsoft YaHei", "Noto Sans SC", "SimHei"] if x in fonts)
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 12,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )


def save(fig, name):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / name, facecolor="white", dpi=140)
    plt.close(fig)


def overview():
    project = frame("signed", "project")
    key = project[
        (project.training == "pooled")
        & (project.alpha == ALPHA)
        & (project.variant == "full_" + KEY)
    ]
    tpr = key.set_index("tag").tpr * 100
    names = ["FGSM", "PGD", "AutoAttack"]
    lows = np.array([tpr[t.lower() + "_4_255"] for t in names])
    highs = np.array([tpr[t.lower() + "_8_255"] for t in names])
    r = frame("checks", "rotations")
    test = r[(r.rotation == 0) & (r.variant == KEY)].set_index("training")
    check(np.isclose(test.loc["pooled", "tpr"] * 100, tpr[FIVE].mean()), "protocol mismatch")
    s = key.iloc[0]
    clean = frame("checks", "noise_calibration")
    b = clean.loc[
        (clean.norm == KEY)
        & (clean.calibration == "normal")
        & (clean.source == "pooled")
        & (clean.tag == "noise_8")
    ].iloc[0]
    fig = plt.figure(figsize=(13, 6.4))
    fig.text(0.053, 0.894, "DSS 在小扰动和未见攻击上的检出率", fontsize=22, weight="bold")
    fig.text(
        0.053,
        0.825,
        "MSTAR   /   ResNet18     ·     10 轮修复，合用 L1 与 L2 距离     ·     各检测器独立校准，目标误报率 5%",
        color=NOTE,
        fontsize=12,
    )
    fig.text(0.053, 0.705, "同一检测器，换扰动预算", fontsize=15, weight="bold")
    fig.text(0.547, 0.705, "同一批测试图，换训练数据", fontsize=15, weight="bold")
    for xx, color, label in [(0.057, RUST, "4/255"), (0.158, SEA, "8/255")]:
        fig.text(xx, 0.638, "●  " + label, color=color, fontsize=12)
    fig.text(
        0.547,
        0.638,
        "五个条件等权，左侧三种攻击用 8/255，另含 CW 和 DeepFool",
        fontsize=10.5,
        color=NOTE,
    )
    a = fig.add_axes([0.15, 0.273, 0.31, 0.33])
    y = np.arange(2, -1, -1)
    a.hlines(y, lows, highs, color=GRID, linewidth=4)
    for x, color, offset, ha in [(lows, RUST, -3, "right"), (highs, SEA, 3, "left")]:
        a.scatter(x, y, s=90, color=color, zorder=3, edgecolor="white", linewidth=1)
        for u, v in zip(x, y, strict=True):
            a.text(u + offset, v, f"{u:.1f}", color=color, ha=ha, va="center", weight="bold")
    a.set_yticks(y, names)
    a.set_ylim(-0.5, 2.5)
    pct_axis(a)
    right = fig.add_axes([0.676, 0.273, 0.281, 0.33])
    rates = test.loc[["pooled", "one_condition", "one_family"], "tpr"].to_numpy() * 100
    colors = [BLUE, BLUE, RUST]
    right.barh(y, rates, height=0.42, color=colors)
    for u, v, color in zip(rates, y, colors, strict=True):
        right.text(u + 2, v, f"{u:.1f}%", va="center", color=color, weight="bold")
    right.set_yticks(y, ["五类混合训练", "留出一种攻击", "留出同组全部攻击"])
    right.set_ylim(-0.5, 2.5)
    pct_axis(right)
    fig.text(0.053, 0.145, "五类混合训练的实测误报", fontsize=12, weight="bold")
    fig.text(
        0.253,
        0.145,
        f"普通图  {int(s.fp)}/{int(s.normal_n)}       未见车辆  {int(s.external_fp)}/{int(s.external_n)}       加均匀噪声的普通图  {int(b['count'])}/{int(b.n)}",
        fontsize=12,
    )
    fig.text(
        0.053,
        0.065,
        "左图固定使用五类混训的检测器。右图将 FGSM、PGD、AutoAttack 归为一组，CW、DeepFool 归为另一组。留出时重新拟合并校准。",
        color=NOTE,
        fontsize=10.5,
    )
    save(fig, "检测结果概览.png")


def trajectories():
    df = frame("checks", "paired_trajectories")
    selected = [("pgd_8_255", "PGD  8/255"), ("cw", "CW"), ("deepfool", "DeepFool")]
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.3), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.087, right=0.955, top=0.76, bottom=0.17, wspace=0.15, hspace=0.23)
    fig.text(0.051, 0.9, "每轮局部修复后，图像和分类输出离起点有多远", fontsize=21, weight="bold")
    fig.text(
        0.051,
        0.835,
        "每列都用同一批底图，分别统计三组图相对各自输入的平均 L2 距离",
        fontsize=12,
        color=NOTE,
    )
    series = [
        ("normal", "干净图", BLUE, "-"),
        ("noisy", "加噪图", GOLD, "--"),
        ("affected", "受扰图", RUST, "-"),
    ]
    for j, (tag, label) in enumerate(selected):
        sample = df[(df.tag == tag) & (df.training == "matched")]
        check(sample.n.nunique() == 1 and len(sample) == 30, "paired plot")
        for i, metric in enumerate(["pixels", "logits"]):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID)
            ax.tick_params(length=0, labelsize=11, colors=NOTE, pad=7)
            ax.set_xticks([1, 2, 4, 6, 8, 10])
            ax.set_xlim(0.7, 10.3)
            for group, name, color, style in series:
                s = sample[sample.group == group].sort_values("step")
                ax.plot(
                    s.step,
                    s[metric],
                    label=name,
                    color=color,
                    ls=style,
                    lw=2.2,
                    marker="o" if group != "noisy" else "s",
                    ms=4,
                )
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(
                    f"{label}    ·    {int(sample.n.iloc[0])} 组", fontsize=13, color=INK, pad=12
                )
            if j == 0:
                ax.set_ylabel(["像素距离", "分类输出距离"][i], labelpad=12)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.963, 0.85),
        columnspacing=1.5,
    )
    fig.text(0.52, 0.083, "修复轮次", ha="center", fontsize=11)
    fig.text(
        0.051,
        0.028,
        "起点是检测器收到的单张图。只将原图分对、受扰后误判的样本纳入统计。曲线均值不能直接当作检出率。",
        color=NOTE,
        fontsize=10.5,
    )
    save(fig, "局部修复的逐轮变化.png")


if __name__ == "__main__":
    setup_font()
    overview()
    trajectories()
