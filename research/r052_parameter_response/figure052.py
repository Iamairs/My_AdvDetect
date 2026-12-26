"""One operating point, kept separate from the retrospective ROC comparisons."""
import numpy as np
import pandas as pd
from common052 import OUT, TAGS
from figure051 import fonts, plt, PercentFormatter
from matplotlib.patches import Patch

INK,SUB,GRID="#132E3A","#475E6B","#DAE5E9"
METHODS = [("kernel_flat","第一名得分的响应","#8395A4"),
           ("kernel_all_share","十类得分的响应占比","#007B73"),
           ("b_raw_pred","末层特征距离","#C4682D")]


def draw(ax, labels, data, limit, ticks):
    y=np.arange(len(labels))
    ax.spines[:].set_visible(False)
    ax.set(xlim=(0,limit*1.17),ylim=(len(y)-.5,-.5),xticks=ticks,yticks=y,yticklabels=labels)
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.tick_params(length=0,pad=9,labelsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.9)
    for i in range(len(labels)-1):
        ax.axhline(i+.5,lw=.8,color=GRID)
    for i,(key,_,color) in enumerate(METHODS):
        value=100*np.array(data[key])
        pos=y+(i-1)*.226
        ax.barh(pos,value,height=.163,color=color)
        for u,s in zip(pos,value):
            text_x=s+.018*limit
            if limit==40 and s<5:
                text_x=5.7
            ax.text(text_x,u,f"{s:.1f}%",va="center",fontsize=10,
                    color=color if i==1 else INK,weight="bold" if i==1 else "normal",
                    bbox={"facecolor":"white","edgecolor":"none","pad":.4})


def figure():
    fonts()
    cells=pd.read_csv(OUT/"coverage/cells.csv",encoding="utf-8")
    data=cells[cells.status=="success"].pivot(index="tag",columns="method",values="rate").loc[TAGS]
    c=pd.read_csv(OUT/"coverage/controls.csv",encoding="utf-8")
    c=c[(c.group=="all")&(c.outcome=="all")]
    controls=c.pivot(index="tag",columns="method",values="rate").loc[["normal","external","gaussian4","speckle"]]
    denominator=c[c.method==METHODS[1][0]].set_index("tag").loc[controls.index,"n"]
    attacks={k:[data[k].iloc[:3].mean(),data[k].iloc[3:6].mean(),*data[k].iloc[6:].tolist()]
             for k,_,_ in METHODS}
    fig,(left,right)=plt.subplots(1,2,figsize=(13.8,7.45),dpi=145)
    fig.subplots_adjust(left=.128,right=.967,top=.71,bottom=.177,wspace=.43)
    fig.text(.036,.925,"参数响应占比对未见车辆误报较少，CW 和 DeepFool 漏检较多",
             fontsize=19,weight="bold",color=INK)
    fig.text(.037,.868,"MSTAR  ·  冻结 ResNet18　　用第 1 折 811 张正常图分别定阈值，目标误报 5%。下图使用第 2 折全部可用图像。",
             color=SUB,fontsize=11)
    fig.legend(handles=[Patch(color=color,label=label) for _,label,color in METHODS],
               ncol=3,loc="upper left",bbox_to_anchor=(.029,.845),frameon=False,
               fontsize=10.5,handlelength=1.25,columnspacing=2.5)
    left.text(0,1.045,"攻击成功样本的检出率",size=13,weight="bold",transform=left.transAxes)
    right.text(0,1.045,"无攻击图像的误报率",size=13,weight="bold",transform=right.transAxes)
    draw(left,["4/255 平均","8/255 平均","CW","DeepFool"],attacks,100,[0,25,50,75,100])
    names=["原始正常图","未见车辆","加性噪声","乘性噪声"]
    draw(right,[f"{s}\n{n:,} 张" for s,n in zip(names,denominator)],controls,40,[0,10,20,30,40])
    right.axvline(5,linestyle=(0,(3,3)),color=INK,linewidth=1.1,zorder=0)
    fig.text(.037,.072,"左图两档预算分别对 FGSM、PGD 和 AutoAttack 等权平均。CW 和 DeepFool 单独统计，各条件重复使用底图。",size=10,color=SUB)
    fig.text(.037,.032,"右图虚线为 5% 误报目标。未见车辆只有 BMP2 和 T72 的正常图。响应占比在首批实验后选定，结果仅供探索。",size=10,color=SUB)
    fig.savefig(OUT/"参数响应与特征距离.png")
    plt.close(fig)


if __name__=="__main__":
    figure()
