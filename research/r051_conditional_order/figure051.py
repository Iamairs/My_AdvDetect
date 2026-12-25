"""The detection operating point and the pair identity are different quantities."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from common051 import TAGS, OUT

INK, SUB = "#122D43", "#486274"
VOTE, MD, OTHER = "#007F83", "#BF5F25", "#72899A"
GRID = "#DCe6ec"
NAMES = ["FGSM  4/255", "PGD  4/255", "AutoAttack  4/255",
         "FGSM  8/255", "PGD  8/255", "AutoAttack  8/255", "CW", "DeepFool"]


def read(name):
    return pd.read_csv(OUT/(name+".csv"), encoding="utf-8")


def fonts():
    families = {font.name for font in font_manager.fontManager.ttflist}
    selected = next(f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"] if f in families)
    plt.rcParams.update({"font.family":selected, "font.size":11, "text.color":INK,
                         "axes.labelcolor":SUB, "xtick.color":SUB, "ytick.color":INK,
                         "axes.unicode_minus":False, "savefig.facecolor":"white"})


def pair_plot():
    fonts()
    results = read("source_labels").query("subset == 'still_wrong'").pivot(
        index="tag", columns="method", values=["source", "n"]).loc[TAGS]
    split = pd.concat([read("disjoint/"+name).query("kind=='corrected'") for name in ["normal", *TAGS]])
    split = split.set_index("tag")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.35), dpi=150)
    fig.subplots_adjust(left=.16, right=.97, top=.72, bottom=.19, wspace=.26)
    fig.text(.04,.91,"同一张图里，不同位置会支持同一组类别吗？", weight="bold", fontsize=20)
    fig.text(.04,.845,"MSTAR  ·  ResNet18　　每个采集场景取一张底图。每张图检查 1,024 对相邻像素，每次只交换一对。",
             color=SUB)
    a, b = axes
    y = np.arange(len(TAGS))
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10)
        ax.set(ylim=(7.65,-.65), xlim=(0,116), xticks=[0,25,50,75,100], yticks=y)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="x", color=GRID, lw=.8)
        for z in [2.5,5.5]:
            ax.axhline(z, lw=.85, color=GRID)
    a.text(0,1.085,"两半位置选中相同的有序类别对",transform=a.transAxes, fontsize=13, weight="bold")
    a.set_yticklabels(NAMES)
    rates = split.loc[TAGS,"repeat_both"].values*100
    a.barh(y, rates, height=.47, color=VOTE)
    for i, v in enumerate(rates):
        a.text(v+1.6, i, f"{v:.1f}%", fontsize=10, va="center", color=INK)
    a.axvline(100*split.loc["normal","repeat_both"], ls=":", color=MD, lw=1.5)
    b.text(0,1.085,"最强偏向中被压低的一类，恰好是真实类别",transform=b.transAxes,
           fontsize=13, weight="bold")
    b.set_yticklabels([])
    for name, color, offset, label in [("corrected_max", VOTE, -.14, "投票结果"),
                                       ("runner_up", OTHER, .14, "直接取原预测第二名")]:
        hit, n = results["source"][name], results["n"][name]
        b.barh(y+offset, hit/n*100, color=color, height=.24, label=label)
        if offset < 0:
            for i, v in enumerate(hit/n*100):
                b.text(v+1.5, i+offset, f"{hit.iloc[i]}/{n.iloc[i]}", size=9.5, va="center")
    fig.text(.04,.072, f"左图每半各 512 对，正常图一致率 {100*split.loc['normal','repeat_both']:.2f}%。右图只核对复算后仍错分的样本。", color=SUB, size=10)
    b.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.025,-.12), ncol=2, fontsize=9.5)
    fig.text(.04,.027,"真标签仅用于事后核对。图中两项比例均不能当作检出率。", color=SUB, size=10)
    fig.savefig(OUT/"类别方向复核.png")
    plt.close(fig)


def detection_plot():
    fonts()
    cells = read("screen_1024_cells")
    summary = read("screen_1024_summary").set_index("method")
    tpr = cells.pivot(index="tag", columns="method", values="tpr").loc[TAGS]
    counts = read("pair_counts").query("method=='corrected_max'").set_index("k")
    fig, (a,b) = plt.subplots(1,2, figsize=(14.1,6.65),dpi=155)
    fig.subplots_adjust(left=.153,right=.955,top=.713,bottom=.225,wspace=.29)
    fig.text(.04,.91,"像素投票能检出多少对抗样本？",size=20,weight="bold")
    fig.text(.04,.84,"MSTAR  ·  ResNet18　　用 811 张正常图定阈值，在另一批 157 张底图上评估。目标正常误报 5%。",color=SUB)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.set_axisbelow(True)
    a.text(0,1.13,"各组中成功攻击的检出率", transform=a.transAxes, size=13, weight="bold")
    b.text(0,1.13,"减少交换次数后，检出率下降多少？", transform=b.transAxes, size=13, weight="bold")
    y = np.arange(len(tpr))
    a.set(xlim=(0,117), ylim=(7.56,-.53), xticks=[0,25,50,75,100], yticks=y, yticklabels=NAMES)
    a.xaxis.set_major_formatter(PercentFormatter(100))
    a.grid(axis="x", color=GRID, lw=.8)
    a.barh(y, tpr["corrected_max"]*100, height=.51, color=VOTE, label="校正后投票")
    a.scatter(tpr["raw_max"]*100, y, s=34, marker="o", facecolor="white", edgecolor=INK,
              lw=1.35, label="直接计票", zorder=3)
    a.scatter(tpr["b_raw_pred"]*100, y, marker="|", color=MD, s=160, lw=2.5,
              label="特征距离", zorder=4)
    for i,v in enumerate(tpr["corrected_max"]*100):
        a.text(103,i, f"{v:.1f}%", color=INK, size=9.5, va="center")
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.03,.99), ncol=3, fontsize=9,
             handlelength=1.25, columnspacing=1.5)
    b.set(ylim=(-3,105), yticks=[0,25,50,75,100], xlim=(-.10,4.1), xticks=np.arange(len(counts)),
          xticklabels=counts.index.astype(str))
    b.yaxis.set_major_formatter(PercentFormatter(100))
    b.grid(axis="y", color=GRID, lw=.8)
    for keys, label, color in [(["pgd_4_255", "autoattack_4_255"], "PGD 与 AA 4/255",VOTE),
                                (["fgsm_4_255"], "FGSM 4/255", MD),
                                (["cw","deepfool"],"CW 与 DeepFool",OTHER)]:
        b.plot(np.arange(len(counts)),100*counts[keys].mean(axis=1),label=label, lw=2.4, ms=5, marker="o",color=color)
    b.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.04,.99), ncol=3, fontsize=8.8,
             columnspacing=1.2, handlelength=1.3)
    b.set_xlabel("像素对数",labelpad=6)
    rates = "，".join(f"{name} {summary.loc[key,'fpr']:.2%}" for name,key in
                     [("直接计票","raw_max"), ("特征距离","b_raw_pred"), ("校正后投票","corrected_max")])
    fig.text(.04,.092,"实测正常误报率分别为"+rates+"。特征距离取 ResNet18 最后一次 ReLU 前的预测类马氏距离。", size=10,color=SUB)
    fig.text(.04,.047,"右图按不同数量将 1,024 对位置拆成互斥组。每组独立校准，按组和条件等权。AA 表示 AutoAttack。", size=10,color=SUB)
    fig.savefig(OUT/"单图投票检出与开销.png")
    plt.close(fig)


if __name__ == "__main__":
    pair_plot()
    detection_plot()
