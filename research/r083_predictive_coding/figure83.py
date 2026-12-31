"""One figure for both scales of gap and the paired operating points."""
from pathlib import Path
import csv
import yaml

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))["output"]
INK, SECOND, LINE = "#162C41", "#435D73", "#DAE3E9"
BLUE, GREEN, RED, PURPLE = "#24599B", "#007C74", "#BE4D27", "#7344A6"


def csvdata(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if n in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = n
            break
    plt.rcParams.update({"font.size": 11.5, "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": SECOND, "xtick.color": SECOND, "ytick.color": SECOND,
                         "axes.edgecolor": LINE, "axes.linewidth": .9})
    fig = plt.figure(figsize=(13.1, 8.6), dpi=140)
    fig.text(.05, .938, "固定类别分差后，预测误差多了多少？", size=21, weight="bold")
    fig.text(.05, .89, "MSTAR  /  ResNet18     受限更新与自由更新的均方误差之差，按样本取中位数。阴影表示正常图中间 50% 的范围。",
             size=12.5, color=SECOND)
    data = csvdata("path.csv")
    for i, groups in enumerate([[("autoattack_8_255", "AA  8/255", BLUE, "o"),
                                 ("pgd_8_255", "PGD  8/255", GREEN, "s")],
                                [("cw", "CW", RED, "o"), ("deepfool", "DeepFool", PURPLE, "^")]]):
        ax = fig.add_axes([.077 + .48*i, .535, .39, .266])
        ax.set_title(["两种 8/255 攻击", "放大纵轴看 CW 与 DeepFool"][i], size=14, weight="bold", loc="left", pad=14)
        X = np.arange(9)
        for key, name, col, mark in [("normal", "正常图", INK, "D"), *groups]:
            table = [r for r in data if r["group"] == key]
            def values(k):
                return np.array([float(r[k]) * 1000 for r in table])
            if key == "normal":
                ax.fill_between(X, values("q25"), values("q75"), color="#DBE4ED", alpha=.95, linewidth=0)
            ax.plot(X, values("median_gap"), marker=mark, ms=5, color=col, lw=2.2,
                    linestyle="--" if mark == "^" else "-", label=name)
        ax.set_xlim(-.12, 8.2)
        ax.set_ylim(0, [14, .60][i])
        ax.set_xticks(X)
        ax.grid(axis="y", lw=.7, color=LINE)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("更新步数", labelpad=3)
        ax.set_ylabel("误差差值  × 1,000")
        ax.legend(ncol=1, loc="upper left", fontsize=10.3, labelspacing=.27,
                  framealpha=.88, facecolor="white", edgecolor="white", borderaxespad=.18)
    fig.text(.05, .41, "八项直接攻击的平均检出率", size=14, weight="bold")
    fig.text(.95, .41, "818 张正常图均误报 40 张", size=11.8, color=SECOND, ha="right")
    summary = {r["method"]: 100*float(r["tpr5"]) for r in csvdata("summary.csv") if r["conditions"] == "eight"}
    vals = [("直接用初始预测误差", "initial", BLUE), ("限制前 9 个主成分", "pca", "#94AABB"),
            ("固定类别分差，取 8 步平均", "gap", GREEN), ("固定类别分差，只看末步", "last", "#94AABB"),
            ("固定类别分差，只看首步", "first", "#94AABB")]
    ax = fig.add_axes([.255, .131, .687, .235])
    for i, (label, method, color) in enumerate(vals):
        y = summary[method]
        ax.barh(i, y, height=.59, color=color)
        ax.text(y+1, i, f"{y:.2f}%", va="center", color=INK, size=11, weight="bold" if method == "gap" else "normal")
    ax.set_yticks(np.arange(len(vals)), [r[0] for r in vals], color=INK)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="x", color=LINE, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    fig.text(.05, .038, "下图按测试 ROC 的 FPR ≤ 5% 比较。用 17° 正常图定阈值后，8 步平均分在 15° 正常图上误报 147 / 818。", color=SECOND)
    fig.savefig(OUT / "轨迹与检出率.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
