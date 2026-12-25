"""Display both benefits and false alarms at unchanged thresholds for the held scenes."""
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
from common051 import P, TAGS, require
from held051 import HELD, H
from figure051 import fonts, read, plt, INK, VOTE, OTHER, MD, GRID, SUB

SERIES = [("corrected_max","校正投票",VOTE), ("raw_max","直接计票",OTHER),
          (H["contrast"],"特征距离",MD)]


def values():
    cells = read("held/results_cells")
    normal = read("held/results_controls").query("split == 'all'")
    ext = read("held/external")
    extra = ext[(ext.fold == P["held_fold"]) & (ext.serial=="all") &
                (ext.label==H["external_class"])].set_index("method")
    tpr = cells.pivot(index="tag", columns="method", values="tpr").loc[TAGS]
    fpr = normal.pivot(index="tag", columns="method", values="fpr")
    sizes = normal.groupby("tag").n.first()
    n = int(extra.loc[SERIES[0][0],"correct"])
    require((extra.correct==n).all(), "different external denominators")
    left = [("八项平均",tpr.mean()), ("PGD 和 AutoAttack",tpr.iloc[[1,2,4,5]].mean()),
            ("FGSM",tpr.iloc[[0,3]].mean()), ("CW",tpr.loc["cw"]), ("DeepFool",tpr.loc["deepfool"])]
    right = [(label+"  ("+str(sizes[tag])+")",fpr.loc[tag])
             for tag,label in [("normal","正常图"),("external","未见车辆"),
                               ("gaussian4","加性噪声"),("speckle","乘性噪声")]]
    right.insert(2, (f"其中判对的 T72  ({n})", extra.correct_alarm/extra.correct))
    return left,right,int(sizes.normal),int(sizes.external)


def plot(left,right,n,m):
    fonts()
    fig,axes = plt.subplots(1,2,figsize=(14.6,7.9),dpi=145)
    fig.subplots_adjust(left=.154,right=.964,top=.70,bottom=.16,wspace=.55)
    fig.text(.044,.917,"留出场景中的检出与误报",size=21,weight="bold")
    fig.text(.044,.857,f"MSTAR  ·  ResNet18　　{n} 张底图用于八组攻击，另有 {m} 张未见车辆图像。各方法沿用同一批 811 张正常图校准的阈值。", color=SUB)
    fig.legend(handles=[Patch(facecolor=color,label=label) for _,label,color in SERIES],
               loc="upper left",bbox_to_anchor=(.036,.835),frameon=False,ncol=3,
               columnspacing=2.2,handlelength=1.5,fontsize=10.5)
    for a,rows,title in zip(axes, (left,right), ("成功攻击的检出率，越高越好","未受攻击图像的误报率，越低越好")):
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=9,labelsize=10)
        a.set_axisbelow(True)
        a.set(xlim=(0,121),ylim=(len(rows)-.52,-.54),yticks=np.arange(len(rows)),
              yticklabels=[row[0] for row in rows],xticks=[0,25,50,75,100])
        a.xaxis.set_major_formatter(PercentFormatter(100))
        a.grid(axis="x",color=GRID,lw=.8)
        a.text(0,1.065,title,transform=a.transAxes,size=13,weight="bold")
        for ix,(key,_,color) in enumerate(SERIES):
            y=np.arange(len(rows))+(ix-1)*.238
            v=np.array([100*row[1][key] for row in rows])
            a.barh(y,v,height=.19,color=color)
            for z,p in zip(y,v):
                a.text(p+1.45,z,f"{p:.1f}%",va="center",size=9,color=INK)
        for x in np.arange(len(rows)-1):
            a.axhline(x+.5,color=GRID,lw=.55)
    fig.text(.044,.065,"左图按攻击条件等权。PGD 和 AutoAttack 合并两档预算共四项，FGSM 有两项。右图括号内为图像数，T72 是未见车辆中的子集。",size=10,color=SUB)
    fig.text(.044,.029,"目标正常误报为 5%。加性噪声标准差为 4/255，乘性噪声的相对标准差为 10%。两组噪声均在原底图上模拟。",size=10,color=SUB)
    fig.savefig(HELD/"留出场景检出与误报.png")
    plt.close(fig)


if __name__=="__main__":
    plot(*values())
