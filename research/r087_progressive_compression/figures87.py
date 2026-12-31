"""Plots made from the locked arrays and audited tables. No model selection."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = HERE.parents[1] / CFG["output"]
NAVY, TEAL, RUST, BLUE = "#16354C", "#00766C", "#B04A32", "#3565AB"
TEXT, PALE, MUTED = "#19374C", "#DCE6E9", "#4E6878"
FONT = next(n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
            if n in {f.name for f in font_manager.fontManager.ttflist})
mpl.rcParams.update({"font.family": FONT, "font.size": 11, "text.color": TEXT, "axes.unicode_minus": False,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": "#FFFFFF", "axes.edgecolor": PALE})


def rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for label, dpi in (("", 174), ("_预览", 86)):
        fig.savefig(OUT / (name+label+".png"), dpi=dpi)
    plt.close(fig)


def paths():
    cfg = [("normal", "15° 正常图", NAVY), ("pgd_8_255", "PGD  8/255", TEAL),
           ("autoattack_8_255", "AutoAttack  8/255", BLUE), ("cw", "CW", RUST),
           ("deepfool", "DeepFool", "#8856A2")]
    dims = [str(x) for x in CFG["prefixes"]] + ["原特征"]
    fig = plt.figure(figsize=(13.5, 8))
    fig.text(.057, .922, "只保留前 8 维，PGD 和 AutoAttack 的误判仍然成立", size=21, weight="bold")
    fig.text(.057, .867, "MSTAR   /   ResNet18      固定原预测车型，逐步增加可用特征，观察它与最强竞争车型的得分差。", size=12, color=MUTED)
    ax = fig.add_axes([.075, .244, .46, .493])
    ax.spines[:].set_visible(False)
    ax.set_xticks(range(len(dims)), dims)
    ax.tick_params(length=0, pad=7)
    ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_ylim(-2, 30.7)
    ax.set_xlim(-.18, 6.4)
    ax.grid(axis="y", color=PALE, lw=.8)
    ax.set_title("预测车型领先的分数，中位数", loc="left", pad=20, size=13, color=NAVY, weight="bold")
    fig.text(.598, .783, "六次压缩都给出原预测的比例", size=13, color=NAVY, weight="bold")
    for j, (key, title, c) in enumerate(cfg):
        with np.load(OUT / "scores" / (key+".npz"), allow_pickle=False) as f:
            y = f["gap"]
            curve = np.c_[y[:, None] - f["ordered_delta"], y]
            values = np.median(curve, 0)
            kept = (f["ordered_pred"] == f["pred"][:, None]).all(1)
        ax.plot(range(7), values, color=c, lw=2.25, marker=("o", "s", "D", "v", "^")[j],
                ms=5.6, alpha=.97, clip_on=False)
        if j < 3:
            ax.text(.01, values[0]+1.0, f"{values[0]:.2f}", color=c, weight="bold", ha="center", size=10.5)
            ax.text(6., values[-1]+1.0, f"{values[-1]:.2f}", color=c, weight="bold", ha="center", size=10.5)
        top = .708-j*.105
        fig.text(.598, top, title, color=c, weight="bold", size=11.6)
        fig.text(.847, top, f"{kept.sum()} / {len(kept)}", ha="right", size=10.6, color=MUTED)
        fig.text(.949, top, f"{kept.mean()*100:.1f}%", weight="bold", ha="right", color=c, size=11.6)
        for w, color in ((1., PALE), (kept.mean(), c)):
            fig.add_artist(mpl.patches.Rectangle((.598, top-.034), .351*w, .013,
                                                transform=fig.transFigure, facecolor=color, edgecolor="none"))
    ax.text(3.05, 2.3, "CW、DeepFool 的分差接近零", ha="center", size=10.8, color=MUTED)
    fig.text(.075, .153, "保留的编码维数", size=11, color=MUTED)
    fig.add_artist(mpl.lines.Line2D([.057, .95], [.12, .12], transform=fig.transFigure, color=PALE, lw=1.2))
    fig.text(.057, .063, "受扰组只统计原图判对、受扰后判错的样本。PGD 和 AutoAttack 在 4/255 下也都保留了 791 / 791 次原误判。",
             color=MUTED, size=11)
    save(fig, "渐进压缩与误判保持")


def comparisons():
    panels = [("", "ordered_gap", "分差轨迹", "原图"),
              ("", "ordered_feature", "特征重建误差", "原图"),
              ("local/", "raw_deep", "原始特征", "同图"),
              ("local/", "ordered_feature", "有序压缩残差", "同图"),
              ("within/", "within_path", "类内有序压缩", "同图"),
              ("within/", "within_full", "类内单次重建", "同图"),
              ("within/", "within_pca", "类内 PCA", "同图"),
              ("within/", "within_md", "类内马氏距离", "同图"),
              ("within/", "previous_neural", "上轮神经流", "同图")]
    fig = plt.figure(figsize=(13.8, 8.8))
    fig.text(.048, .922, "加入同图参照后，单次重建和简单距离也能检出大部分直接攻击",
             size=19.4, weight="bold")
    fig.text(.048, .866, "MSTAR   /   ResNet18     同图方法都使用相同的 8 份细节重采样。迁移两列只改变受扰图的来源模型。",
             size=11.8, color=MUTED)
    x = [.314, .45, .58, .71, .834, .937]
    for x1, x2, label, color in ((.265, .50, "直接攻击 · 8 项", NAVY), (.53, .758, "迁移 TPR@5% · 各 6 项", BLUE),
                                  (.784, .97, "固定误报率 · 越低越好", RUST)):
        fig.text((x1+x2)*.5, .795, label, weight="bold", size=11.6, color=color, ha="center")
        fig.add_artist(mpl.lines.Line2D([x1, x2], [.78, .78], transform=fig.transFigure, color=color, lw=1.0))
    fig.text(.048, .736, "参照", size=11, color=MUTED)
    fig.text(.113, .736, "检测依据", size=11, color=MUTED)
    for col, title in zip(x, ("AUROC", "TPR@5%", "VGG19", "ViT-Tiny", "常规车", "未见车")):
        fig.text(col, .736, title, color=MUTED, ha="center", size=11)
    for i, (path, method, desc, style) in enumerate(panels):
        data = {(r["source"], r["conditions"]): r for r in rows(path+"summary.csv") if r["method"] == method}
        item = data["resnet18", "eight"]
        numbers = list(map(float, (item["auroc"], item["tpr5"], data["vgg19", "six"]["tpr5"],
                                   data["vit_tiny_patch16", "six"]["tpr5"], item["fixed_fpr"], item["external_fpr"])))
        y = .678 - .062*i - .01*(i >= 2) - .01*(i >= 4)
        if i in (2, 4, 8):
            fig.add_artist(mpl.lines.Line2D([.048, .97], [y+.043, y+.043], transform=fig.transFigure, color=PALE, lw=1))
        if method == "within_md":
            fig.add_artist(mpl.patches.Rectangle((.037, y-.018), .944, .056,
                                                  transform=fig.transFigure, color="#E1F3ED", zorder=-2))
        weight = "bold" if method == "within_md" else "normal"
        fig.text(.048, y, style, color=MUTED, size=10.7)
        fig.text(.113, y, desc, weight=weight, size=11.4)
        for j, (col, value) in enumerate(zip(x, numbers)):
            color = NAVY if j < 2 else BLUE if j < 4 else RUST if value > .08 else TEAL
            fig.text(col, y, f"{100*value:.2f}%", color=color, ha="center", weight=weight, size=11.6)
    fig.add_artist(mpl.lines.Line2D([.048, .97], [.124, .124], transform=fig.transFigure, color=PALE, lw=1))
    fig.text(.048, .077, "TPR@5% 允许在 818 张常规正常图中最多误报 40 张。固定误报率使用 409 张 17° 校准图确定的阈值。",
             color=MUTED, size=10.7)
    fig.text(.048, .035, "各条件等权。所有方案都在同一折上探索，图中浅色行是后续单图复核的简单对照。", color=MUTED, size=10.7)
    save(fig, "压缩方式与同图对照")


if __name__ == "__main__":
    paths()
    comparisons()
