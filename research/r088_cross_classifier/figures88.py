"""Generate the plots from frozen detections and the paired intervals."""
import csv
import hashlib
import json
from pathlib import Path

import yaml
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = HERE.parents[1] / P["output"]
NAVY, MID, PALE = "#123049", "#506775", "#D9E4E8"
BLUE, SEA, RED, GOLD = "#2D68A4", "#00766A", "#B14B2D", "#B47D22"
GRAY = "#7993A3"
DS = {"mstar": "MSTAR", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
MODELS = {"resnet18": "ResNet18", "vgg19": "VGG19", "mobilenet_v1": "MobileNetV1",
          "mobilenet_v3_large": "MobileNetV3-L", "vit_tiny_patch16": "ViT-Tiny"}
font = next(n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
            if n in {f.name for f in font_manager.fontManager.ttflist})
mpl.rcParams.update({"font.family": font, "font.size": 11, "text.color": NAVY,
                     "axes.unicode_minus": False, "xtick.color": MID, "ytick.color": MID,
                     "axes.labelcolor": MID, "figure.facecolor": "#FFFFFF", "axes.edgecolor": PALE})


def table(name):
    with (OUT / (name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot(fig, name):
    for suffix, dpi in (("", 174), ("_预览", 88)):
        fig.savefig(OUT / (name+suffix+".png"), dpi=dpi, facecolor="white")
    plt.close(fig)


def xaxis(ax, xmax, ticks):
    ax.spines[:].set_visible(False)
    ax.set_xlim(0, xmax)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE, lw=.7)
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))


def overview():
    main = [r for r in table("summary") if r["panel"] == "three"]
    val = {(r["dataset"], r["target"], r["method"]): r for r in main}
    limits = {(r["dataset"], r["target"]): r for r in table("intervals")
              if r["panel"] == "three" and r["method"] == "within_md" and
              r["metric"] == "tpr5" and not r["subtract"]}
    fig = plt.figure(figsize=(14.6, 8.5))
    fig.text(.044, .914, "同图马氏距离在 MSTAR 的三个卷积网络上检出率高，在 CIFAR 上明显下降",
             size=19, weight="bold")
    fig.text(.044, .860, "直接成功样本  ·  FGSM、PGD、AutoAttack 各占三分之一，预算均为 8/255。误报率的分母包括所有正常测试图。", size=12, color=MID)
    a = fig.add_axes([.242, .178, .356, .558])
    b = fig.add_axes([.775, .178, .166, .558])
    xaxis(a, 100, [0, 20, 40, 60, 80, 100])
    xaxis(b, 12, [0, 3, 6, 9, 12])
    for ax in (a, b):
        ax.set_ylim(10.8, -.65)
        for y in (3.8, 7.4):
            ax.axhline(y, color=PALE, lw=1)
    b.axvline(5, ls=(0, (4, 3)), lw=1.2, color=RED)
    fig.text(.044, .78, "数据集", size=12, weight="bold")
    fig.text(.13, .78, "分类器", size=12, weight="bold")
    fig.text(.242, .78, "TPR@5%", size=13, weight="bold")
    fig.text(.321, .78, "●  同图马氏距离", color=SEA, size=11)
    fig.text(.449, .78, "◆  普通单图马氏距离", color=GRAY, size=11)
    fig.text(.643, .78, "检出率", size=12, ha="center", weight="bold", color=SEA)
    fig.text(.714, .78, "AUROC", size=12, ha="center", weight="bold")
    fig.text(.775, .78, "固定阈值误报率", size=12, weight="bold")
    for i, r in enumerate(k for k in main if k["method"] == "within_md"):
        ds, name = r["dataset"], r["target"]
        y = i + .6*(i >= 4) + .6*(i >= 7)
        fy = .178+.558*(10.8-y)/11.45
        if i in (0, 4, 7):
            fig.text(.044, fy, DS[ds], va="center", size=12, weight="bold")
        fig.text(.13, fy, MODELS[name], va="center", size=11)
        fig.text(.714, fy, f'{float(r["auc"])*100:.2f}%', va="center", ha="center", size=11)
        t = 100*float(r["tpr5"])
        s = 100*float(val[ds, name, "ordinary_md"]["tpr5"])
        u = limits[ds, name]
        a.plot([100*float(u["low"]), 100*float(u["high"])], [y+.05, y+.05], lw=3, color=SEA, alpha=.6)
        a.scatter(s, y-.21, color=GRAY, s=40, marker="D", clip_on=False, zorder=3)
        a.scatter(t, y+.05, color=SEA, s=72, edgecolor="white", linewidth=.7, zorder=4)
        fig.text(.643, fy, f"{t:.2f}%", va="center", ha="center", color=SEA, fontsize=11, weight="bold")
        fp = 100*float(r["fpr"])
        color = BLUE if fp <= 5 else RED
        b.barh(y, fp, color=color, alpha=.9, height=.35)
        b.text(max(5.32, fp+.23), y, f"{fp:.2f}%", va="center", ha="left", color=color, fontsize=10.6)
    fig.text(.044, .072, "绿色短线为 95% 重抽区间。三列数值均为同图马氏距离的结果。右图虚线为 5% 目标，阈值由各组正常校准图确定。", color=MID, size=11)
    fig.text(.044, .032, "每个分类器使用相同的正常测试底图。MSTAR 有 818 张，CIFAR-10 和 CIFAR-100 各有 2,000 张。", color=MID, size=10.5)
    plot(fig, "不同分类器与数据集")


def mechanism():
    fig = plt.figure(figsize=(14.2, 7.9))
    fig.text(.045, .91, "正常图改判时，分数也会升高", size=21, weight="bold")
    fig.text(.045, .85, "ResNet18  ·  正常图按 8 个重采样版本是否出现改判分组。虚线对应正常图最多误报 5% 的检测线。", color=MID, size=12)
    labels = [("正常图，全程未改判", BLUE), ("正常图，至少改判一次", RED), ("PGD  8/255，成功误判样本", SEA)]
    axes = []
    for i, ds in enumerate(DS):
        folder = OUT / ds / "resnet18" / "scores"
        with np.load(folder / "normal.npz") as neg, np.load(folder / ("pgd_8_255.npz" if i == 0 else "pgd.npz")) as pos:
            x = neg["values"][:, 0]
            mask = (neg["views"] != neg["views"][:, :1]).any(1)
            t = np.sort(x)[len(x)-int(.05*len(x))-1]
            y = pos["values"][pos["valid"], 0]
        ax = fig.add_axes([.067+.32*i, .29, .272, .38])
        axes.append(ax)
        ax.set_title(DS[ds], fontsize=15, color=NAVY, loc="left", weight="bold", pad=16)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_ylim(-.03, 1.035)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        if i:
            ax.set_yticklabels([])
        ax.set_xscale("log")
        ax.tick_params(which="minor", length=0)
        ax.set_xlim(.001, 500)
        ax.set_xticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.grid(axis="y", color=PALE, lw=.8)
        ax.axvline(1, lw=1.3, color=MID, ls="--")
        for j, v in enumerate([x[~mask], x[mask], y]):
            q = np.sort(v/t)
            ax.step(np.r_[.00001, q, 5000], np.r_[1., 1.-np.arange(1, len(q)+1)/len(q), 0.],
                    where="post", lw=2.1, color=labels[j][1], label=labels[j][0])
        ax.scatter(1., (y > t).mean(), s=62, color=SEA, edgecolors="white", zorder=5)
        left = .067+.32*i
        fig.text(left, .198, f"PGD 检出   {(y > t).sum()}/{len(y)}   ·   {(y > t).mean()*100:.2f}%",
                 size=12, weight="bold", color=SEA)
        fig.text(left, .144, f"正常图改判 {mask.sum()}/{len(x)}，占误报 {((x > t) & mask).sum()}/{(x > t).sum()}",
                 size=10.7, color=MID)
    axes[0].set_ylabel("组内高于该分数的比例", labelpad=8)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="center", bbox_to_anchor=(.5, .781), ncol=3, frameon=False, fontsize=11.5)
    fig.text(.045, .047, "横轴为检测分数与本组检测线的比值，采用对数刻度。越靠右，分数越高。每条曲线与竖线相交处对应该组的报警比例。", color=MID, size=11)
    plot(fig, "正常改判与PGD检出")


if __name__ == "__main__":
    report = hashlib.sha256((OUT / "report.json").read_bytes()).hexdigest()
    for filename in ("audit.json", "intervals.json"):
        if json.loads((OUT / filename).read_text(encoding="utf-8"))["report"] != report:
            raise ValueError(filename)
    overview()
    mechanism()
