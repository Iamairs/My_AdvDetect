"""Generate the two explanatory figures from verified local scores and held sample IDs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax

from report055 import KEY, REPORT
from path055 import center, segment, scale_on_normal, score
from screen055 import threshold
from source055 import BASE, HERE, OUT, read, require
from validate055 import V, read_result

F = yaml.safe_load((HERE / "figure.yaml").read_text(encoding="utf-8"))
M, B = V["main_pair"]
INK = "#142d43"
GRAY = "#495e71"
RULE = "#d6e0e5"
BLUE = "#2b5994"
TEAL = "#007766"
ORANGE = "#bb4a1e"
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.labelcolor": GRAY,
        "font.size": 12,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.unicode_minus": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def visual(title, sub):
    fig = plt.figure(figsize=(15, 8.65))
    fig.text(0.053, 0.912, title, weight="bold", fontsize=24)
    fig.text(0.054, 0.856, sub, fontsize=14, color=GRAY)
    for y in [0.808, 0.106]:
        fig.add_artist(
            Line2D([0.054, 0.947], [y, y], transform=fig.transFigure, color=RULE, lw=1.15)
        )
    return fig


def finish(fig, name):
    path = OUT / "figures"
    path.mkdir(exist_ok=True, parents=True)
    fig.savefig(path / (name + ".png"), dpi=F["dpi"], facecolor="white")
    plt.close(fig)


def examples():
    classes = read(BASE / "archive.json")["classes"]
    fit = read_result(M, "fit")
    ratio = scale_on_normal(fit[M], fit[B])
    cal = read_result(M, "cal")
    cut = threshold(score(cal[M], cal[B], ratio))

    def one(which):
        spec = F[which]
        a = read_result(M, spec["tag"])
        take = a["ids"] == spec["id"]
        require(take.sum() == 1 and (which == "ordinary" or a["success"][take][0]), "example ID")
        x, u = a[M][take].astype(float), a[B][take].astype(float)
        e, t, j = segment(x, u, ratio)
        return (
            center(x)[0],
            center(u)[0] * ratio,
            e[0],
            t[0],
            j[0],
            softmax(x).max(),
            softmax(u).max(),
            classes[a["label"][take][0]],
        )

    x, u, e, t, j, p, q, c = one("same")
    order = np.argsort(-x)
    y = classes[order[0]]
    require(t == 1 and p > 0.99 and q > 0.99 and x.argmax() == u.argmax(), "shared confident error")
    fig = visual(
        "两种可以从分类得分中读出的异常",
        f"MSTAR 第 2 折实测样本     /     ResNet18 与 MobileNetV1 各看一次同一张图     /     统一报警阈值 {cut:.2f}",
    )
    fig.text(0.054, 0.746, "两边都判为同一种车，分差却很不同", weight="bold", fontsize=17)
    fig.text(
        0.054,
        0.695,
        f"PGD 8/255   ·   真类 {c}，两边给 {y} 的概率都超过 99%",
        color=GRAY,
        fontsize=12,
    )
    ax = fig.add_axes([0.113, 0.272, 0.343, 0.365])
    for i, k in enumerate(order):
        ax.plot([x[k], u[k]], [i, i], color="#bac8d1", lw=2.3, zorder=2)
    ax.scatter(x[order], np.arange(10), s=57, c=BLUE, zorder=3, label="ResNet18")
    ax.scatter(u[order], np.arange(10), s=53, c=ORANGE, marker="D", zorder=3, label="MobileNetV1")
    ax.set_yticks(np.arange(10), [classes[k] for k in order], fontsize=10.7)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(-20, 41, 10))
    ax.tick_params(axis="x", labelsize=10)
    ax.axvline(0, color="#c3d0d7", lw=1.3)
    ax.grid(axis="x", color="#edf1f3")
    ax.set_xlim(-21, 43)
    ax.legend(loc="lower right", frameon=False, fontsize=10.8, handletextpad=0.2)
    ax.set_xlabel("减去各自均值、统一尺度后的类别得分", fontsize=11.3, labelpad=7)
    fig.text(
        0.054,
        0.147,
        f"首类保持不变，整组差异 {e:.2f} 直接作为分数，报警。",
        fontsize=12.8,
        color=TEAL,
        weight="bold",
    )
    fig.text(0.525, 0.746, "两边意见不同，主模型能坚持多久？", weight="bold", fontsize=17)
    fig.text(
        0.525, 0.695, "主模型的第一名还领先多少分？降到零时，两类打平。", fontsize=12, color=GRAY
    )
    ax = fig.add_axes([0.57, 0.272, 0.355, 0.365])
    ax.axhline(0, color="#a5b5c1", ls="--", lw=1.35)
    result = {}
    for tag, label, color in [("ordinary", "普通图", TEAL), ("disagree", "CW", ORANGE)]:
        x, u, e, t, j, _, _, _ = one(tag)
        y = x.argmax()
        result[tag] = e / t
        left, right = x[y] - x[j], u[y] - u[j]
        ax.plot([0, 1], [left, right], color=color, lw=2.6)
        ax.scatter(t, 0, s=75, color=color, edgecolor="white", zorder=4)
        ax.annotate(
            f"{label}   {100*t:.2f}% 改判",
            (t, 0),
            xytext=(0.035, -5.32) if tag == "disagree" else (0.52, 2.12),
            fontsize=11.5,
            color=color,
            weight="bold",
            arrowprops=dict(arrowstyle="-", color=color),
        )
    ax.set_ylim(-10.7, 3.4)
    ax.set_xlim(-0.025, 1.015)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([-10, -8, -6, -4, -2, 0, 2])
    ax.tick_params(labelsize=10.4)
    ax.grid(axis="y", color="#edf1f3")
    ax.set_ylabel("首类领先分数", fontsize=11.3)
    ax.set_xlabel("辅助模型在两组得分中的权重", fontsize=11.3, labelpad=7)
    fig.text(
        0.525,
        0.147,
        f"普通图 {result['ordinary']:.2f}，放行。CW 图 {result['disagree']:.2f}，报警。",
        weight="bold",
        color=TEAL,
        fontsize=12.8,
    )
    fig.text(
        0.054,
        0.050,
        "右图只对两组现成得分做加权。普通图比较 2S1 和 BMP2，CW 图比较 BMP2 和 T72。实际检测直接计算交点，无须反复运行网络。",
        fontsize=11.5,
        color=GRAY,
    )
    finish(fig, "类别得分与改判示例")


def findings():
    a = pd.read_csv(REPORT / "summary.csv")
    f = a[(a.main == M) & (a.aux == B) & (a.alpha == 0.05)].set_index("method")
    transfer = pd.read_csv(REPORT / "transfer.csv")
    mask = transfer.tag.str.endswith("_255")
    values = transfer[mask].groupby(["method", "source"]).tpr.mean().unstack()
    fig = visual(
        "同一对分类器，换一批扰动后还能检出多少？",
        "ResNet18 负责分类，MobileNetV1 辅助检测。所有方法都在相同的 811 张正常图上定阈值，目标误报率 5%。",
    )
    panels = [
        (
            0.055,
            "针对主模型的样本",
            ["前六项", "CW", "DeepFool", "八项平均"],
            f[["six", "cw", "deepfool", "tpr"]].T,
        ),
        (
            0.522,
            "按生成样本时使用的模型分组",
            ["ResNet18", "MobileNetV1", "VGG19", "ViT-Tiny"],
            values[[M, B, "vgg19", "vit_tiny_patch16"]].T,
        ),
    ]
    for i, (start, title, labels, frame) in enumerate(panels):
        fig.text(start, 0.745, title, weight="bold", fontsize=17)
        ax = fig.add_axes([start + 0.092, 0.244, 0.302, 0.414])
        for k, method in enumerate(["pid", "energy", KEY]):
            pos = np.arange(4) + (k - 1) * 0.229
            color = [BLUE, "#a5b5c0", TEAL][k]
            v = frame[method].to_numpy() * 100
            ax.barh(pos, v, height=0.188, color=color)
            for a, b in zip(v, pos):
                ax.text(
                    a + 1.5,
                    b,
                    f"{a:.1f}",
                    va="center",
                    fontsize=10.7,
                    color=INK,
                    weight="bold" if k == 2 else "normal",
                )
        ax.set_yticks(range(4), labels, fontsize=11.3)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, 115)
        ax.tick_params(axis="x", labelsize=10)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e8edef", lw=1)
        ax.set_axisbelow(True)
        ax.set_xlabel("等权平均检出率（%）", fontsize=11.5, labelpad=7)
    for x, l, c in [
        (0.16, "PID 首类概率", BLUE),
        (0.391, "整组得分差异", "#a5b5c0"),
        (0.627, "整组差异除以首类保持比例", TEAL),
    ]:
        fig.add_artist(
            Line2D(
                [x, x + 0.023],
                [0.143, 0.143],
                transform=fig.transFigure,
                lw=9,
                solid_capstyle="butt",
                color=c,
            )
        )
        fig.text(x + 0.032, 0.143, l, fontsize=12, va="center")
    fig.text(
        0.055,
        0.057,
        "前六项指 FGSM、PGD、AutoAttack 各两档预算。右侧只统计前六项中来源模型与主模型原图都判对、受扰后都判错的样本。",
        fontsize=11.3,
        color=GRAY,
    )
    finish(fig, "直接与迁移样本的对照")


if __name__ == "__main__":
    examples()
    findings()
