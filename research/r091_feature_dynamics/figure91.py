"""Compare the same pairs at every time, and separate fixed from ROC thresholds."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q = yaml.safe_load((HERE/"analysis.yaml").read_text(encoding="utf-8"))
OUT = ROOT/Q["runs"]["r091"]
ink, muted = "#18364A", "#476074"
blue, teal, red, violet = "#1A5DAC", "#007C73", "#C44A29", "#795195"
name = "动态过程中的分离与误报"


def rows(key, file="summary"):
    with (ROOT/Q["runs"][key]/(file+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def new_page(main_title, subtitle):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "text.color": ink, "xtick.color": muted, "ytick.color": muted})
    fig = plt.figure(figsize=(15, 10), facecolor="white")
    fig.text(.041, .944, main_title, fontsize=22, weight="bold", color=ink)
    fig.text(.043, .9, subtitle, fontsize=12.5, color=muted)
    return fig


def panel(fig, x, y, heading, sub, ylim, ticks, end=16):
    fig.text(x-.012, y+.298, heading, fontsize=15.5, color=ink, weight="bold")
    fig.text(x-.012, y+.258, sub, fontsize=11.2, color=muted)
    ax = fig.add_axes((x+.02, y, .406, .225))
    ax.spines[:].set_visible(False)
    ax.set_xlim(.8, end + end*.22)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks, [str(i)+"%" for i in ticks])
    ax.set_xticks([1, 2, 4, 8, 12, 16] if end == 16 else range(1, end+1))
    ax.tick_params(axis="both", length=0, labelsize=10, pad=6)
    ax.grid(axis="y", color="#DCE6ED", linewidth=.9)
    return ax


def line(ax, values, color, label, offset=0., style="-", dots=True):
    x = np.arange(1, len(values)+1)
    ax.plot(x, values, color=color, lw=2.35, linestyle=style, marker="o" if dots else None, markersize=4)
    ax.text(len(x)+len(x)*.016, values[-1]+offset, label+"\n"+f"{values[-1]:.2f}%",
            fontsize=10.2, color=color, va="center", weight="bold", linespacing=1.25)


def export(fig, target):
    fig.savefig(OUT/(target+".png"), dpi=180)
    plt.close(fig)
    with Image.open(OUT/(target+".png")) as im:
        im.convert("RGB").resize((1500, 1000), Image.Resampling.LANCZOS).save(OUT/(target+"_预览.png"))


def series(table, path, metric="tpr5", n=16):
    return [float(table[f"{path}_{i:02}"][metric])*100 for i in range(1, n+1)]


def render():
    fig = new_page("起初分数相近，迭代后还能分开吗？",
                   "MSTAR   /   ResNet18　　上排跟踪相同的图对，下排比较检测效果。横轴均为迭代步数。")
    matched = [r for r in rows("r091", "comparison/matched") if r["conditions"] == "eight"]
    a, b, c = matched[:3]
    ax = panel(fig, .055, .535, "只配平第 1 步的位移", "2,594 张次，每张与 40 张正常图比较，纵轴为受扰图分数更高的比例。",
               (44, 103), [50, 60, 70, 80, 90, 100])
    def prob(r):
        return [100*float(r[f"pc_shift_{t:02}"]) for t in range(1, 17)]
    line(ax, [100*float(a["md_signed"])]*16, muted, "马氏距离", 1.9, ":", False)
    line(ax, [100*float(a["pc_00"])]*16, teal, "初始误差", 2.4, "--", False)
    line(ax, prob(a), blue, "位移", -5.1)
    ax = panel(fig, .534, .535, "再配平迭代前就能读到的预测误差", "固定同一批 482 张次，只改变正常对照图。两条线的起点均人为配平。",
               (36, 77), [40, 50, 60, 70])
    line(ax, prob(c), blue, "仅配位移")
    line(ax, prob(b), red, "两项都配")
    ax.axhline(50, color=muted, ls=":", lw=1, zorder=0)
    ax.text(3.1, 70.8, "其中 444 张次来自 CW 和 DeepFool", fontsize=11, color=muted)
    table = {r["method"]: r for r in rows("r091") if r["conditions"] == "eight"}
    ax = panel(fig, .055, .135, "预测编码位移的检出和误报同时上升",
               "蓝线是控制住测试误报后的检出率。红线和紫线沿用各步在 17° 定好的阈值。",
               (5, 90), [10, 30, 50, 70, 90])
    for k, color, word in [("tpr5", blue, "TPR@5%"), ("external_fpr", violet, "未见车误报"),
                           ("fixed_fpr", red, "常规误报")]:
        line(ax, series(table, "pc_shift", k), color, word, {"tpr5": 1.8, "external_fpr": -2.0}.get(k, 0.))
    ax = panel(fig, .534, .135, "多步稀疏编码对两类攻击的漏检增加",
               "各步按同一批正常图计算 TPR@5%。六项覆盖 FGSM、PGD、AutoAttack 两档强度。",
               (35, 104), [40, 60, 80, 100])
    six = {r["method"]: r for r in rows("r092") if r["conditions"] == "six" and r["source"] == "resnet18"}
    data = rows("r092", "metrics")
    line(ax, series(six, "sparse"), teal, "六项均值", -.5)
    for method, title, color, shift in [("cw", "CW", blue, 3.4), ("deepfool", "DeepFool", red, -2.2)]:
        byattack = {r["method"]: r for r in data if r["attack"] == method}
        line(ax, series(byattack, "sparse"), color, title, shift)
    fig.text(.043, .066, "上排的比例只针对离线匹配的图对，单图检测不使用配对信息。下排用 818 张 15° 正常图，每步在不超过 40 张误报时计算检出率。", color=muted, fontsize=11.4)
    fig.text(.043, .031, "直接八项共 5,792 张次，按条件等权。未见车为另 1,013 张正常图。固定阈值用 409 张 17° 正常图校准，未按测试俯仰角调整。", color=muted, fontsize=11.4)
    export(fig, name)


if __name__ == "__main__":
    render()
