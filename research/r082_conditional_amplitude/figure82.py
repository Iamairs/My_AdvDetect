"""One static comparison of attack results and empirical clean-score tails."""
import csv
from pathlib import Path

from model82 import OUT, P, S, np, indices
from report82 import collect

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

INK, GREY, BG = "#1b3040", "#465f73", "#dbe3e8"
COLORS = ["#087d71","#bc591b","#5c669e"]
MARKS = ["o","s","^"]
NAMES = ["difference","log_difference","md_signed"]
LEGEND = ["线性预测误差差值","PixelCNN 负对数概率差值","ReLU 前马氏距离"]
TAGS = ["FGSM  4/255","PGD  4/255","AutoAttack  4/255","FGSM  8/255","PGD  8/255",
        "AutoAttack  8/255","CW","DeepFool","八项平均"]


def main():
    for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"font.size":12,"axes.unicode_minus":False,"text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":GREY,"ytick.color":INK})
    fig = plt.figure(figsize=(14,10.5),dpi=135)
    fig.text(.055,.95,"MSTAR / ResNet18    两次预测的误差变化能检出哪些攻击？",
             size=21,weight="bold")
    fig.text(.055,.91,"15° 第 2 折，818 张正常图与 5,792 张次直接攻击成功样本。每种方法在同一批正常图上误报 40 张。",
             size=13,color=GREY)
    handles=[Line2D([],[],linestyle="none",marker=m,markersize=8,color=c,label=v)
             for c,m,v in zip(COLORS,MARKS,LEGEND)]
    fig.legend(handles=handles,loc="center left",ncol=3,frameon=False,bbox_to_anchor=(.04,.865),
               columnspacing=2.3,handletextpad=.3)
    with (OUT/"metrics.csv").open(encoding="utf-8") as fp:
        data = {(r["method"],r["attack"]):r for r in csv.DictReader(fp) if r["source"]=="resnet18"}
    for k,(metric,title) in enumerate([("auroc","AUROC"),("tpr5","TPR@5%")]):
        ax = fig.add_axes([.208+.393*k,.456,.352,.337])
        ax.set_title(title, fontsize=15,weight="bold",loc="left",pad=10)
        ys = np.arange(len(TAGS))
        ax.axhspan(7.5,8.5,color="#f1f5f8")
        for j,(method,col,mark) in enumerate(zip(NAMES,COLORS,MARKS)):
            values = np.array([float(data[method,t][metric]) for t in P["direct"]])
            v = np.r_[values,values.mean()]
            yy = ys+.21*(j-1)
            ax.scatter(v,yy,c=col,marker=mark,s=36,zorder=3)
        ax.set(yticks=ys,yticklabels=TAGS if not k else [], ylim=(8.6,-.6))
        ax.set_xlim((.48,1.02) if not k else (-.02,1.02))
        ax.set_xticks(np.linspace(.5,1,6) if not k else np.linspace(0,1,6))
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="x",color=BG,lw=.8)
        ax.axhline(5.5,color=BG,lw=1)
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    methods,cuts,packs = collect()
    normal = packs["normal"]
    fig.text(.055,.364,"正常图里，2S1 的分数偏高",size=16,weight="bold")
    fig.text(.055,.325,"每条横线表示该组分数的第 10 到第 90 百分位，圆点为中位数。竖虚线右侧会报警。",color=GREY)
    for k,method in enumerate(NAMES[:2]):
        j=methods.index(method)
        ax=fig.add_axes([.209+.393*k,.108,.345,.16])
        tag = normal["label"] == 0
        cut=indices(normal["values"],S["alpha"])[j]
        views=[normal["values"][~tag,j],normal["values"][tag,j],
               packs["autoattack_8_255"]["values"][:,j],packs["cw"]["values"][:,j]]
        for a,x in enumerate(views):
            q=np.percentile(x,[10,50,90])
            color=[GREY,"#b34d27","#00786d","#4f648d"][a]
            ax.plot([q[0],q[2]],[a,a],lw=3,color=color,solid_capstyle="round")
            ax.scatter(q[1],a,s=60,color=color,zorder=3)
        ax.axvline(cut,ls="--",lw=1.55,c=INK)
        ax.set_title(("线性版" if not k else "PixelCNN")+f"    误报中有 {(normal['values'][tag,j]>cut).sum()}/40 张 2S1",
                     size=12,loc="left")
        ax.set(yticks=np.arange(4),ylim=(3.45,-.45),
               yticklabels=[] if k else ["其余九类正常图","2S1 正常图","AutoAttack  8/255","CW"])
        ax.grid(axis="x",color=BG,lw=.75)
        ax.tick_params(length=0,labelsize=11,pad=8)
        ax.locator_params(axis="x",nbins=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.055,.028,"图中虚线由测试集 ROC 确定，只用于相同误报下的比较。17° 正常图校准后直接使用的误报率另列于实验记录。",
             size=11,color=GREY)
    fig.savefig(OUT/"检测结果与正常分数.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
