"""Plot previously measured differences and paired uncertainty. No inference."""
import json
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))["output"]
DEV = OUT / "development"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / "plot_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def main():
    data = pd.read_csv(DEV / "differences.csv", encoding="utf-8").sort_values("observed")
    scores = pd.read_csv(DEV / "summary.csv", encoding="utf-8").set_index("method")
    audit = json.loads((DEV / "audit.json").read_text(encoding="utf-8"))
    ink, sub, mute = "#163143", "#425F73", "#DFE7EC"
    network, linear = "#B44624", "#007366"
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 12, "text.color": ink, "ytick.color": sub, "xtick.color": sub})
    fig = plt.figure(figsize=(13.2, 7.6), facecolor="white")

    def label(x, y, s, size=11, color=ink, **kw):
        fig.text(x, y, s, fontsize=size, color=color, **kw)

    label(.046, .919, "网络给两组区域的预测过于相似", 23, weight="bold")
    label(.046, .863, "每张图比较两组细节各自引起的车型分差变化。两次变化越接近，下图的数值越小。", 13, sub)
    ax = fig.add_axes([.082, .505, .871, .265])
    x = np.arange(1, len(data) + 1)
    ax.vlines(x, data.network, data.observed, colors=mute, linewidth=2.5)
    styles = [("observed", "实测", ink, "o"), ("linear", "线性回归", linear, "s"),
              ("network", "网络预测", network, "D")]
    for k, name, color, marker in styles:
        ax.scatter(x, data[k], s=50, marker=marker, c=color, linewidths=.5, edgecolors="white",
                   zorder=3, label=name)
    ax.set_xlim(.5, len(data)+.5)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(-.08, 2.45)
    ax.legend(frameon=False, ncol=3, bbox_to_anchor=(1.02, 1.27), loc="upper right",
              handletextpad=.25, columnspacing=1.5, fontsize=11.5)
    label(.046, .796, "两组影响之差的均方根", 12, weight="bold")
    label(.512, .42, "24 张普通开发图，按实测差异从小到大排序", 11, sub, ha="center")
    for lab in ax.spines.values():
        lab.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#EBF0F3")
    ax.tick_params(length=0, pad=7)

    label(.046, .335, "网络比对照多了多少预测损失？", 15, weight="bold")
    label(.046, .284, "横线表示按场景重抽得到的 95% 区间", 11, sub)
    bx = fig.add_axes([.179, .101, .36, .148])
    keys = ["linear", "fixed", "independent"]
    bx.axvline(0, lw=1.3, c=ink)
    for j, key in enumerate(keys):
        r = scores.loc[key]
        bx.plot([r.lo, r.hi], [j]*2, color=network, linewidth=2)
        bx.scatter(r.main_minus_control, j, c=network, s=40, zorder=2)
        bx.text(.386, j, f"{r.main_minus_control:+.3f}", color=network, va="center", fontsize=11)
    bx.set_ylim(2.5, -.5)
    bx.set_xlim(-.012, .46)
    bx.set_yticks(range(3), ["线性回归", "固定相关性", "假设两组独立"], fontsize=11)
    bx.set_xticks([0, .1, .2, .3])
    bx.tick_params(axis="x", labelsize=10)
    bx.set_axisbelow(True)
    bx.grid(axis="x", color="#EDF1F4")
    bx.tick_params(length=0, pad=7)
    for lab in bx.spines.values():
        lab.set_visible(False)
    label(.596, .335, "误差集中在哪一步？", 15, weight="bold")
    label(.596, .28, "分差变化的均方根误差，越低越好", 11, sub)
    for j, (key, name, col) in enumerate([("network", "网络", network), ("linear", "线性", linear)]):
        left = .815 + j*.093
        label(left, .218, name, 11, col, weight="bold")
        for u, k in enumerate(["common_rmse", "difference_rmse"]):
            label(left, .159-u*.061, f"{audit['parts'][key][k]:.3f}", 13, col, weight="bold")
    label(.596, .159, "两组的平均影响", 12)
    label(.596, .098, "两组影响之差的一半", 12)
    label(.046, .017, "每张图含 45 对车型，仅 20 个独立场景。损失按图内 45 对的二维负对数似然取均值。这里未评价对抗检测率。", 10.5, sub)
    path = OUT / "两组响应在正常图上的预测表现.png"
    fig.savefig(path, dpi=155)
    plt.close(fig)
    with Image.open(path) as im:
        im.thumbnail((1200, 720))
        im.save(OUT / "preview.png")
    print("Wrote figure", path.name)


if __name__ == "__main__":
    main()
