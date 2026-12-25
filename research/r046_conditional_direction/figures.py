"""Compact figures from frozen out-of-fold tables. Values are model-equal percentages."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
import numpy as np

from study import MODELS, OUT, TAGS, read, require

NAMES = ["ResNet18", "VGG19", "MobileNetV1", "ViT-Tiny/16"]
KEYS = ["standard", "proj", "phase_standard", "gap_change", "noise_gap", "pixel", "grad",
        "low_margin", "low_confidence"]
LABELS = ["标准化投影", "未标准化投影", "随机方向标准化", "去噪前后分差变化", "加噪前后分差变化",
          "像素残差均方", "分差梯度长度", "原始分差小", "最大概率低"]
TAG_NAMES = ["FGSM\n4/255", "PGD\n4/255", "AA\n4/255", "FGSM\n8/255",
             "PGD\n8/255", "AA\n8/255", "CW", "DeepFool"]
INK, MUTED, TEAL, ORANGE, LINE = "#122938", "#536976", "#007B72", "#AF4C27", "#D9E3E7"
font = Path("C:/Windows/Fonts/msyh.ttc")
if font.is_file():
    plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
plt.rcParams.update({"axes.unicode_minus": False, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "font.size": 11, "figure.facecolor": "white"})


def input_table(key):
    return pd.read_csv(OUT / (key + ".csv"), encoding="utf-8")


def grid():
    metrics, summary = input_table("metrics"), input_table("summary")
    main = metrics.groupby(["method", "tag"]).tpr.mean().unstack().loc[KEYS, TAGS]
    agg = summary[summary.model == "mean"].set_index("method").loc[KEYS]
    values = np.column_stack((main, agg[["eight", "normal", "normal_wrong", "external"]])) * 100
    require(np.allclose(values[:, :8].mean(1), values[:, 8]), "average mismatch")
    height, width = values.shape
    fig = plt.figure(figsize=(15.4, 7.8), dpi=150)
    fig.text(.025, .927, "MSTAR 单图检测结果", fontsize=22, weight="bold")
    fig.text(.025, .871, "四个模型等权平均，单位为 %。每种方法用另一折的正常图独立定阈值，目标误报 5%。", color=MUTED)
    ax = fig.add_axes([.165, .175, .815, .56])
    ax.set_xlim(-.5, width-.5)
    ax.set_ylim(height-.5, -.5)
    ax.set_xticks(range(width), TAG_NAMES + ["八项\n平均", "全部\n正常图", "自然\n错分图", "未见\n车辆"])
    ax.set_yticks(range(height), LABELS)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=9)
    ax.get_yticklabels()[0].set_color(TEAL)
    ax.get_yticklabels()[0].set_weight("bold")
    for row, col in np.ndindex(values.shape):
        val = values[row, col]
        base = TEAL if col < 9 else ORANGE
        alpha = min(.96, .04 + .9*val/100)
        ax.add_patch(plt.Rectangle((col-.49, row-.482), .98, .964, facecolor=base, alpha=alpha))
        ax.text(col, row, f"{val:.1f}", ha="center", va="center", fontsize=11,
                color="white" if alpha > .62 else INK, weight="bold" if col == 8 or row == 0 else "normal")
    for col in [2.5, 5.5, 7.5, 8.5]:
        ax.axvline(col, color="white", lw=4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(3.8, -1.73, "成功攻击检出率  ↑", color=TEAL, ha="center", fontsize=12, weight="bold")
    ax.text(10, -1.73, "正常图误报率  ↓", color=ORANGE, ha="center", fontsize=12, weight="bold")
    fig.text(.025, .095, "AA 为 AutoAttack。CW、DeepFool 只统计两次历史推理都成功的样本。自然错分图包含在全部正常图中。", fontsize=10, color=MUTED)
    fig.text(.025, .045, "每个分类器有 2,425 张常规正常图，另有 2,967 张未见车辆图，仅覆盖 BMP2 和 T72。已有缓存用于探索，结果不代表独立盲测。", fontsize=10, color=MUTED)
    fig.savefig(OUT / "单图检出与误报.png")
    plt.close(fig)


def impact():
    d = input_table("intervals")
    b = input_table("variance_bins")
    t = input_table("score_diagnostics")
    fig = plt.figure(figsize=(13.4, 7.5), dpi=150)
    fig.text(.04, .925, "条件方差估计是否有用？", fontsize=21, weight="bold")
    sigma = read(OUT / "selection.json")["chosen"]
    fig.text(.04, .86, f"固定人工噪声标准差 {sigma}/255，每张图重复 4 次。左图只看正常图，右图比较同一批成功样本。", color=MUTED)
    ax, bar = fig.add_axes([.085, .22, .36, .51]), fig.add_axes([.65, .22, .30, .51])
    for plot in (ax, bar):
        for k in ("top", "right", "left"):
            plot.spines[k].set_visible(False)
        plot.spines["bottom"].set_color(LINE)
        plot.tick_params(length=0, pad=8)
        plot.set_axisbelow(True)
    b = b[(b.role == "normal") & (b.direction == "decision")]
    actual = d[(d.protocol == "fixed") & (d.reference == "proj") & (d.group == "eight")].set_index("model")
    home = t[t.tag == "normal"].set_index("model")
    cap = max(b.expected.max(), b.empirical.max()) * 1.12
    ax.plot([0, cap], [0, cap], color="#91A5AD", linestyle="--", lw=1.3)
    colors = [TEAL, "#3663A6", "#865596", ORANGE]
    for i, name in enumerate(MODELS):
        sub = b[b.model == name].sort_values("bin")
        ax.plot(sub.expected, sub.empirical, color=colors[i], marker="o", ms=5, lw=1.5,
                label=NAMES[i], markeredgecolor="white", markeredgewidth=.45)
    ax.set_xlim(0, cap)
    ax.set_ylim(0, cap)
    ax.grid(color=LINE, lw=.7)
    ax.set_xlabel("估计的方向方差")
    ax.set_ylabel("实际投影平方均值")
    ax.legend(frameon=True, facecolor="white", edgecolor="white", fontsize=9,
              ncol=1, loc="lower right", framealpha=.95)
    ax.set_title("估计值和真实波动是否一致？", loc="left", pad=18, weight="bold")
    bar.axvline(0, ls="--", color="#8298A6", lw=1.25)
    br = actual.loc[MODELS + ["mean"]]
    low = br.diff_low.min()*100
    high = br.diff_high.max()*100
    margin = max(abs(low), abs(high), .1) * 1.3
    bar.set_xlim(-margin, margin)
    bar.set_ylim(4.5, -.65)
    bar.set_yticks(range(5), [*NAMES, "四模型均值"])
    for j, row in enumerate(br.itertuples()):
        col = colors[j] if j < 4 else INK
        mid = row.difference*100
        bar.plot([row.diff_low*100, row.diff_high*100], [j, j], color=col, lw=2.3)
        bar.scatter(mid, j, c=col, s=38, zorder=4)
        bar.text(mid, j-.23, f"{mid:+.2f}", va="center", ha="center", fontsize=10, color=col)
    bar.set_xlabel("标准化后检出率的变化（百分点）")
    bar.set_title("除以方差后，八项平均检出率提高多少？", loc="center", pad=18, weight="bold")
    require(set(home.index) == set(MODELS), "normal models")
    fig.text(.04, .088, "每个模型按估计方差分成五组，两轴都以人工噪声方差为单位。虚线表示两者相等。", fontsize=10, color=MUTED)
    fig.text(.04, .042, "右图为标准化投影减未标准化投影。沿用各自的校准阈值，横线为按采集场景配对重抽样的 95% 区间。", fontsize=10, color=MUTED)
    fig.savefig(OUT / "条件方差验证.png")
    plt.close(fig)


if __name__ == "__main__":
    grid()
    impact()
