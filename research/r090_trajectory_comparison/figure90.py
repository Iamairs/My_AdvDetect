"""同一张图并排呈现直接八项、固定误报和同来源六项。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from compare90 import OUT, P, M, read


def render():
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    index = {(r["name"], r["source"], r["conditions"]): r for r in read(OUT / "汇总.csv")}
    fig = plt.figure(figsize=(15, 9.4), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1500), ylim=(940, 0))
    ax.axis("off")
    ink, muted = "#152E43", "#476275"
    blue, red, teal = "#226295", "#B44927", "#006E69"

    def label(x, y, s, size=12, color=ink, weight="normal", align="left"):
        ax.text(x, y, s, fontsize=size, ha=align, va="center", color=color, weight=weight)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))

    label(47, 48, "三种特征轨迹检测方法与同图重采样对照", 23, weight="bold")
    label(48, 92, "MSTAR  /  冻结 ResNet18     ·     17° 正常图校准，15° 第 2 折测试     ·     所有数值均为百分比", 13, muted)
    cols = [378, 513, 648, 799, 934, 1085, 1220, 1355]
    groups = [(0, 2, "直接攻击  ·  八项等权", blue),
              (3, 4, "固定 FPR  ·  越低越好", red),
              (5, 7, "按攻击来源比较 TPR@5%  ·  六项等权", teal)]
    for start, end, title, color in groups:
        left, right = cols[start], cols[end] + 112
        label((left + right) / 2, 140, title, 12.5, color, "bold", "center")
        rect(left, 160, right - left, 2.5, color)
    headers = ["AUROC", "TPR@5%", "固定 TPR", "常规图", "未见车", "直接", "VGG19", "ViT-Tiny"]
    for x, s in zip(cols, headers):
        label(x + 56, 190, s, 12, muted, "bold", "center")
    label(48, 190, "检测方式", 12, muted, "bold")
    rect(39, 208, 1435, 1.5, "#CDDBE3")
    for i, k in enumerate(P["figure"]):
        name = M[k][0]
        row = index[name, "resnet18", "eight"]
        y = 239 + i * 54 + (i >= 3) * 12 + (i >= 5) * 12
        if i in (3, 5):
            rect(39, y - 33, 1435, 1.5, "#CDDBE3")
        if k == "md":
            rect(39, y - 25, 1435, 50, "#EDF7F6")
        elif i % 2 == 0:
            rect(39, y - 25, 1435, 50, "#F6F9FB")
        title = name.replace("单图马氏距离（末次 ReLU 前）", "单图 · ReLU 前马氏距离").replace(
            "单图马氏距离（末层池化）", "单图 · 末层马氏距离")
        label(48, y - 1, title, 12.5, ink, "bold" if i < 3 or k == "md" else "normal")
        values = [row[f] for f in ("auroc", "tpr5", "fixed_tpr", "fixed_fpr", "external_fpr")]
        values.extend(index[name, src, "six"]["tpr5"] for src in P["sources"])
        for j, (x, raw) in enumerate(zip(cols, values)):
            color = blue if j < 3 else red if j < 5 else teal
            p = float(raw)
            label(x + 56, y - 7, f"{p*100:.2f}", 12.2, color, "bold" if k == "md" else "normal", "center")
            rect(x, y + 11, 112, 5, "#DCE5EB")
            rect(x, y + 11, 112 * p, 5, color)
    rect(39, 783, 1435, 1.5, "#CDDBE3")
    label(48, 810, "TPR@5% 用测试正常图控制误报，最多 40/818 张。固定 TPR 和固定 FPR 共用各方法在 409 张校准图上定好的阈值。", 11.5, muted)
    label(48, 849, "六项含 FGSM、PGD、AutoAttack 各 4/255 和 8/255。八项另含 CW 和 DeepFool。右侧三列只改变攻击来源，被测模型始终为 ResNet18。", 11.5, muted)
    label(48, 888, "前三行是最初方案。单图对照只处理一次输入。同图方法把待测图与 8 份局部细节重采样图进行比较，均无需干净原图。", 11.5, muted)
    path = OUT / "三种方法与同图对照.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").resize((1500, 940), Image.Resampling.LANCZOS).save(
            OUT / "三种方法与同图对照_预览.png")


if __name__ == "__main__":
    render()
