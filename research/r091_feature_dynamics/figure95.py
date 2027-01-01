"""The same examples across depth. Keep offline pairs separate from ROC operating points."""
from figure91 import new_page, panel, line, rows, series, export, np, blue, red, teal, muted, violet, ink

name = "残差块如何改变正常图和受扰图的差异"


def chart(fig, x, y, title, desc, lim, ticks):
    ax = panel(fig, x, y, title, desc, lim, ticks, end=9)
    ax.set_xticks(range(1, 10), ["入口"]+[str(i) for i in range(1, 9)])
    return ax


def render():
    fig = new_page("同样的输入微扰，经过八个残差块会发生什么？",
                   "MSTAR   /   ResNet18　　横轴表示保留真实非线性到哪个残差块。上排用干净原图解释现象，下排只用待测单图。")
    paired = rows("r091", "comparison/gate_paired_steps")
    key = "pgd_8_255"
    target = [r for r in paired if r["group"] == key and r["reference"] == "normal"]
    ax = chart(fig, .055, .535, "791 对图从几乎持平到逐层分开",
               "直接 PGD 8/255。纵轴为受扰图的偏移超过自己干净原图的比例。",
               (42, 76), [45, 50, 55, 60, 65, 70, 75])
    ax.axhline(50, color=muted, lw=1.3, ls=":")
    prob = np.array([float(r["higher"])*100 for r in target])
    line(ax, prob, blue, "末层")
    ax.text(1.0, prob[0]+5.3, f"{prob[0]:.2f}%", color=blue, fontsize=10.4, weight="bold")
    ax.text(1.1, 45.9, "同一批图逐层比较，配对比例不等于单图检出率。", fontsize=10.6, color=muted, bbox=dict(facecolor="white", edgecolor="none", pad=1))

    data = next(r for r in rows("r091", "comparison/gate_paired") if r["group"] == key)
    x = np.arange(3)
    ax = panel(fig, .534, .535, "差异主要来自后续变化抵消得更少",
               "同批 791 对图，均值按受扰减干净计算。误差线为场景重抽的 95% 区间。",
               (-29, 108), [], end=9)
    ax.set_xlim(-.54, 2.54)
    ax.set_xticks(x, ["新增偏移自身", "与已有偏移的交叉项", "二者之和"])
    ax.set_yticks([-20, 0, 20, 40, 60, 80, 100], ["−20", "0", "20", "40", "60", "80", "100"])
    ax.axhline(0, color=muted, lw=1.1)
    for i, (col, color) in enumerate([("new_power", muted), ("interaction", teal), ("net", blue)]):
        value, low, high = (float(data[col+k]) for k in ("", "_low", "_high"))
        ax.bar(i, value, width=.49, color=color, alpha=.95, zorder=2)
        ax.vlines(i, low, high, color=ink, lw=1.5, zorder=3)
        ax.hlines([low, high], i-.065, i+.065, color=ink, lw=1.7, zorder=3)
        ax.text(i, high+4 if value > 0 else low-10, f"{value:+.2f}", color=color, weight="bold",
                ha="center", fontsize=11.5, zorder=3)
    data = rows("r095")
    eight = {r["method"]: r for r in data if r["conditions"] == "eight"}
    ax = chart(fig, .055, .135, "直接八项的检出率连续上升",
               "每步允许 40 张误报。红线另用该步在 17° 正常图上定好的阈值。",
               (0, 68), [0, 10, 20, 30, 40, 50, 60])
    for name_, word, color, delta in [("auroc", "AUROC", muted, 0), ("tpr5", "TPR@5%", blue, 2),
                                       ("fixed_fpr", "固定误报", red, -2.5)]:
        line(ax, series(eight, "drift", name_, 9), color, word, delta)
    ax = chart(fig, .534, .135, "换攻击来源后，检出率没有跟着上升",
               "同样的六项攻击，纵轴均为 TPR@5%。被测模型始终是 ResNet18。",
               (-3, 40), [0, 10, 20, 30, 40])
    for src, label, color, d in [("resnet18", "直接攻击", blue, 0), ("vgg19", "来自 VGG19", teal, 4.3),
                                 ("vit_tiny_patch16", "来自 ViT", violet, -.45)]:
        six = {r["method"]: r for r in data if r["conditions"] == "six" and r["source"] == src}
        line(ax, series(six, "drift", "tpr5", 9), color, label, d)
    fig.text(.043, .066, "入口处只保留首个 ReLU 和最大池化的非线性，其余开关按待测图固定。末层等于直接测量四对正负微扰的平均特征偏移。偏移用马氏距离平方衡量。",
             fontsize=11.2, color=muted)
    fig.text(.043, .031, "下排按攻击条件等权。六项包含 FGSM、PGD、AutoAttack 各两种强度，八项另含 CW 和 DeepFool。常规正常图 818 张，固定阈值校准图 409 张。",
             fontsize=11.2, color=muted)
    export(fig, name)


if __name__ == "__main__":
    render()
