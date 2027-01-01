"""Visual comparison of paired responses. The x axis on the left is a cosine, not an accuracy."""
import csv
from pathlib import Path

import numpy as np
import yaml
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager

HERE = Path(__file__).resolve().parent
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = HERE.parents[1] / P["output"]
FONT = next(n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
            if n in {f.name for f in font_manager.fontManager.ttflist})
NAVY, GREEN, RUST, BLUE = "#14354C", "#087B6B", "#BD552B", "#3766AC"
MUTED, LINE = "#506776", "#DCE6EB"
mpl.rcParams.update({"font.family": FONT, "font.size": 11, "text.color": NAVY, "axes.unicode_minus": False,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": "#FFFFFF", "axes.edgecolor": LINE})


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    names = {"mstar": "MSTAR", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
    groups = [r for r in read("pairs.csv") if r["target"] == "resnet18"]
    stage = [r for r in read("stages.csv") if r["target"] == "resnet18" and r["feature"] != "md"]
    fig = plt.figure(figsize=(14.2, 7.4))
    fig.text(.044, .9, "MSTAR 上，重采样不同区域会让受扰图的特征朝相近方向变化", size=20, weight="bold")
    fig.text(.044, .837, "ResNet18   /   PGD 8/255   ·   同一底图成对比较，分别有 791、1,833、1,591 对。全程固定类中心，去掉改判带来的分数跳变。",
             size=11.5, color=MUTED)
    left = fig.add_axes([.13, .27, .34, .37])
    right = fig.add_axes([.565, .255, .346, .406])
    fig.text(.044, .745, "分开改两组小块，比较末层特征的变化方向", size=13.2, weight="bold")
    fig.text(.54, .745, "同一层的特征变化，受扰图是正常图的多少倍", size=13.2, weight="bold")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=8)
        ax.set_axisbelow(True)
    left.set_ylim(-.62, 2.65)
    left.set_xlim(-.56, 1.04)
    left.set_xticks([-.5, 0, .5, 1], ["-0.5", "0", "0.5", "1"])
    left.set_yticks([2, 1, 0], names.values())
    left.grid(axis="x", color=LINE, lw=.9)
    left.axvline(0, color="#95AAB5", lw=1.15)
    for i, ds in enumerate(names):
        for role, offset, color, label in (("normal", .164, BLUE, "正常图"), ("direct", -.164, RUST, "受扰图")):
            r = next(a for a in groups if a["dataset"] == ds and a["group"] == role)
            low, mid, high = [float(r[k]) for k in ("cosine_p05", "half_cos", "cosine_p95")]
            y = 2-i+offset
            left.plot([low, high], [y, y], lw=6, color=color, alpha=.22, solid_capstyle="round")
            left.scatter(mid, y, s=72, c=color, edgecolors="white", linewidth=1.2, zorder=3, label=label if i == 0 else None)
            left.text(mid-.048, y, f"{mid:.2f}", color=color, va="center", ha="right", weight="bold", size=11)
    left.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=10.5)
    left.set_xlabel("两组位移的余弦相似度，越接近 1 越同向", labelpad=10)
    right.set_xlim(-.1, 6.65)
    right.set_xticks(range(7), ["像素", "首卷积", "阶段1", "阶段2", "阶段3", "阶段4", "池化"])
    right.set_yscale("log")
    right.set_ylim(.9, 83)
    right.set_yticks([1, 2, 4, 8, 16, 32, 64], [str(2**i)+"×" for i in range(7)])
    right.grid(axis="y", lw=.9, color=LINE)
    for (ds, title), color in zip(names.items(), (GREEN, BLUE, RUST)):
        ratios = [float(r["ratio"]) for r in stage if r["dataset"] == ds]
        right.plot(np.arange(7), ratios, marker="o", ms=6.8, color=color, lw=2.4, label=title)
        right.text(6.12, ratios[-1], f"{ratios[-1]:.1f}×", weight="bold", color=color, va="center", fontsize=11)
    right.legend(loc="upper left", frameon=False, fontsize=10.5, borderaxespad=.1)
    right.set_xlabel("四个残差阶段均取完整特征图，最后一步取空间均值", labelpad=12, fontsize=10.5)
    fig.text(.044, .093, "左图的点是中位数，浅色线段是第 5 至 95 百分位。右图先求输入与 8 个重采样版本均值的逐维平方差，再比较两组的中位数。", size=10.8, color=MUTED)
    fig.text(.044, .047, "两图只用于分析检测信号的来源。原检测器推理时只处理一张输入及其 8 个版本，无需配对图。", size=10.8, color=MUTED)
    for suffix, dpi in (("", 166), ("_预览", 90)):
        fig.savefig(OUT / ("同图重采样为何有效"+suffix+".png"), dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    main()
