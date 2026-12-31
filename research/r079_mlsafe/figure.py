"""Single comparison figure: each row uses the same pool of negatives and attacks."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))["output"]
INK, DIM = "#102e40", "#40596a"
BLUE = LinearSegmentedColormap.from_list("hits", ["#f1f7fb", "#b1d5e6", "#5499b9", "#10506e"])
ORANGE = LinearSegmentedColormap.from_list("alarms", ["#fcf7f0", "#f6c596", "#dc844e", "#943a1d"])
FONT = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
BOLD = font_manager.FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
TAGS = ["fgsm_4_255", "pgd_4_255", "autoattack_4_255", "fgsm_8_255",
        "pgd_8_255", "autoattack_8_255", "cw", "deepfool"]
GROUPS = [
    ("监督训练  ·  LeNet", [
        ("paper", "guided", "五层 Guided Grad-CAM"),
        ("paper", "conv", "五层 Guided（BN 前）"),
        ("paper", "cam", "五层 Grad-CAM"),
        ("paper", "bp", "只用 Guided BP"),
        ("paper", "texture", "只用六个纹理量"),
        ("paper", "moments", "只用四个统计量")]),
    ("监督训练  ·  单层 Guided Grad-CAM", [
        ("layers", "relu", "首个 ReLU"),
        ("layers", "layer1", "Layer 1"),
        ("layers", "layer2", "Layer 2"),
        ("paper", "single", "Layer 3"),
        ("layers", "layer4", "Layer 4")]),
    ("仅正常图  ·  手工特征", [
        ("paper", "clean_guided", "五层 Guided Grad-CAM"),
        ("paper", "clean_conv", "五层 Guided（BN 前）"),
        ("paper", "clean_cam", "五层 Grad-CAM"),
        ("paper", "clean_bp", "只用 Guided BP"),
        ("paper", "clean_single", "Layer 3 Guided Grad-CAM"),
        ("paper", "clean_texture", "只用六个纹理量"),
        ("paper", "clean_moments", "只用四个统计量"),
        ("paper", "explanation", "显著特征的平均绝对偏差")]),
    ("仅正常图  ·  CNN 学习特征", [
        ("normal", "guided_cam", "五层 Guided Grad-CAM"),
        ("normal", "cam", "五层 Grad-CAM"),
        ("normal", "weighted", "加权通道（求和前）"),
        ("normal", "joint", "激活与梯度联合输入"),
        ("normal", "activation", "只用激活")]),
    ("仅正常图  ·  Layer 3 到预测类别中心的欧氏距离（旧基线）", [
        ("r076", "activation", "激活"),
        ("r076", "cam", "Grad-CAM"),
        ("r076", "guided_cam", "Guided Grad-CAM")])]


def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    summary = {(r["protocol"], r["method"]): r for r in read("summary.csv")}
    scores = {(r["protocol"], r["method"], r["attack"]): float(r["tpr05"])
              for r in read("attacks.csv")}
    assert set(summary) == {(g, key) for _, rows in GROUPS for g, key, _ in rows}
    height = 4.34 + sum(1.06 + .89*len(rows) for _, rows in GROUPS) + 2.05
    fig = plt.figure(figsize=(17.45, 11.8 * height / 26.85), dpi=160)
    ax = fig.add_axes([0.032, 0.036, 0.946, 0.938])
    ax.set_xlim(0, 17.84)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def label(x, y, value, size=11, color=INK, bold=False, left=False):
        ax.text(x, y, value, va="center", ha="left" if left else "center", color=color,
                fontsize=size, fontproperties=BOLD if bold else FONT)

    label(0, 0.52, "MSTAR 多层显著图检测结果", 21, bold=True, left=True)
    label(0, 1.53, "ResNet18    /    17° 拟合与校准    /    17° 留出 412 张，15° 测试 818 张，未见车辆 1,013 张，攻击成功 5,792 次", 11.6, DIM, left=True)
    label(0, 3.22, "输入或消融条件", 11.2, bold=True, left=True)
    cols = [3.85 + i * 1.01 for i in range(8)] + [12.19, 13.28, 14.61, 15.82, 17.03]
    label((cols[0]+cols[7])/2, 2.55, "测试误报率不超过 5% 时的检出率（%）", 11.4, "#145576", True)
    label((cols[8]+cols[9])/2, 2.55, "八组平均（%）", 11.4, "#145576", True)
    label((cols[10]+cols[12])/2, 2.55, "固定阈值误报（%）", 11.4, "#a44a21", True)
    titles = ["FGSM 4", "PGD 4", "AA 4", "FGSM 8", "PGD 8", "AA 8", "CW", "DeepFool",
              "TPR@5%", "AUROC", "17°", "15°", "未见车辆"]
    for x, txt in zip(cols, titles):
        label(x, 3.44, txt, 10.3, DIM, True)
    y = 4.34
    for title, rows in GROUPS:
        ax.add_patch(Rectangle((0, y-.41), 17.63, .82, color="#ecf1f4", lw=0))
        label(.09, y, title, 11.5, bold=True, left=True)
        y += .9
        for group, key, text in rows:
            row = summary[group, key]
            values = [scores[group, key, tag] for tag in TAGS]
            values.extend([float(row["tpr05"]), float(row["auc"]), float(row["dev_fpr"]),
                           float(row["fixed_fpr"]), float(row["external_fpr"])])
            label(.09, y, text, 10.9, left=True)
            for i, (x, v) in enumerate(zip(cols, values)):
                strength = v if i < 10 else min(v/.65, 1.)
                color = BLUE(strength) if i < 10 else ORANGE(strength)
                width = .985 if i < 8 else 1.06
                ax.add_patch(Rectangle((x - width/2, y-.42), width, .84, color=color, lw=0))
                label(x, y, f"{100*v:.1f}", 10.8, "white" if strength >= .68 else INK, i >= 8)
            y += .89
        y += .16
    label(0, y+.27, "AA 为 AutoAttack。4、8 表示扰动预算为 4/255、8/255。蓝色越深，检出率或 AUROC 越高。橙色越深，误报越多。", 10.8, DIM, left=True)
    label(0, y+1.10, "监督训练使用 FGSM 和 PGD。新训练的网络取三个种子的均值。固定阈值仅用 409 张 17° 正常图确定。另有 412 张 17° 图只用于测误报。", 10.8, DIM, left=True)
    assert y+1.4 < height
    fig.savefig(OUT / "多层显著图检测对照.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
