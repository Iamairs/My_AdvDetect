"""What the classifier amplifies, and how much a single test image reveals."""
from matplotlib.ticker import NullLocator
from figure91 import new_page, panel, rows, export, np, blue, red, teal, muted, violet

name = "真实扰动的放大与单图检测"


def axis(fig, x, y, title, desc, limits, ticks, labels, log=False):
    ax = panel(fig, x, y, title, desc, limits, [], end=9)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(.90, 11.13)
    ax.set_xticks(range(1, 10), ["入口"] + [str(i) for i in range(1, 9)])
    ax.set_yticks(ticks, labels)
    ax.tick_params(labelsize=9.8)
    return ax


def trace(ax, data, key, value, color, dy=0):
    ax.plot(np.arange(1, 10), data, color=color, lw=2.35, marker="o", ms=4)
    ax.annotate(key+"\n"+value, (9, data[-1]), xytext=(6, dy),
                textcoords="offset points", va="center", fontsize=10.6,
                color=color, linespacing=1.22, weight="bold")


def render():
    fig = new_page("能看到真实的扰动时，差异会沿网络逐步放大",
                   "MSTAR   /   ResNet18　　左列用真实干净原图作参照，右列只读待测图。折线图横轴为入口池化和八个残差块。")
    all_rows = rows("r091", "comparison/true_layers")
    cw = [r for r in all_rows if r["group"] == "cw" and int(r["stage"]) >= 0]
    assert [int(t["stage"]) for t in cw] == list(range(9))
    ax = axis(fig, .055, .535, "CW 与等长的普通噪声逐渐分开",
              "604 张底图。纵轴为相对原图的特征均方差中位数，采用对数刻度。",
              (.00008, 1.9), [.0001, .001, .01, .1, 1], ["0.0001", "0.001", "0.01", "0.1", "1"], True)
    for field, label, color in [("actual_median", "CW", blue), ("noise_median", "普通噪声", teal)]:
        v = [float(a[field]) for a in cw]
        trace(ax, v, label, f"{v[-1]:.6f}".rstrip("0"), color)
    ax.text(1, .0210, "0.000844", color=blue, fontsize=9.7, weight="bold")
    ax.text(1, .00018, "0.000427", color=teal, fontsize=9.7, weight="bold")
    ax = axis(fig, .534, .535, "用正负微扰检测同一批 CW，效果很弱",
              "每一步都与 818 张正常图比较。TPR@5% 最多允许 40 张误报。",
              (-1, 72), [0, 10, 20, 30, 40, 50, 60, 70], [f"{z}%" for z in range(0, 71, 10)])
    values = {r["method"]: r for r in rows("r095", "metrics")
              if r["source"] == "resnet18" and r["attack"] == "cw"}
    ax.axhline(50, xmax=.79, color=muted, lw=1.2, ls=":")
    for key, label, color in [("auroc", "AUROC", blue), ("tpr5", "TPR@5%", red)]:
        v = [float(values[f"drift_{i:02}"][key])*100 for i in range(1, 10)]
        trace(ax, v, label, f"{v[-1]:.2f}%", color)
    ax.text(1.03, 34, "末层只检出 80 / 604 张", fontsize=11.6, color=muted, weight="bold")
    ax = axis(fig, .055, .135, "同一批底图上的三种 PGD 都有放大",
              "94 张共同成功的底图。以入口为 1，比较相对普通噪声的放大倍数。",
              (.3, 27.2), [1, 5, 10, 15, 20, 25], ["1", "5", "10", "15", "20", "25"])
    groups = {r["source"]: r for r in rows("r091", "comparison/true_checks")
              if r["scope"] == "common" and r["attack"] == "pgd_8_255"}
    hits = {r["source"]: r for r in rows("r091", "comparison/gate_common")
            if r["attack"] == "pgd_8_255"}
    ax2 = axis(fig, .534, .135, "单图检出对攻击来源很敏感",
               "同一批 94 张底图。纵轴为 TPR@5% 对应的检出张数。",
               (-.5, 21), [0, 5, 10, 15, 20], ["0", "5", "10", "15", "20"])
    # Only the two endpoint counts are used for the common subset.
    ax2.set_xlim(.46, 3.54)
    kinds = [("resnet18", "直接", blue, 0), ("vgg19", "VGG19", teal, 7),
             ("vit_tiny_patch16", "ViT", violet, -8)]
    ax2.set_xticks([1, 2, 3], ["直接攻击", "VGG19 来源", "ViT 来源"])
    for j, (source, label, color, dy) in enumerate(kinds, 1):
        a, b = groups[source], hits[source]
        assert int(a["n"]) == int(b["n"]) == 94
        v = [float(a["relative_"+str(i)]) for i in range(9)]
        trace(ax, v, label, f"{v[-1]:.2f} 倍", color, dy)
        for shift, key, fill in [(-.16, "01", "#ADBFCC"), (.16, "09", color)]:
            n = int(b["hits_drift_"+key])
            ax2.bar(j+shift, n, width=.295, color=fill, zorder=2)
            ax2.text(j+shift, n+.5, str(n), fontsize=11.4, ha="center", color=muted if shift < 0 else color,
                     weight="bold")
    ax2.text(2.14, 17.9, "灰柱为入口，彩柱为末层", ha="left", fontsize=11, color=muted)
    fig.text(.043, .065, "上排的普通噪声沿随机高斯方向逐图匹配 CW 的实际像素改变量总长度。左上两条线分别取中位数，两数之比与逐图比值的中位数不同。",
             color=muted, fontsize=11.1)
    fig.text(.043, .032, "下排为 PGD 8/255，普通均匀噪声采用相同逐像素上限。左下先对每张图计算攻击与噪声的特征均方差之比，再除以入口比值，最后取中位数。",
             color=muted, fontsize=11.1)
    export(fig, name)


if __name__ == "__main__":
    render()
