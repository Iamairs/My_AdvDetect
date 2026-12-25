"""Two explanatory panels. Plot paired diagnostics only, never detection rates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from experiment import OUT, TAGS

INK, BODY, BLUE, AMBER = "#102D40", "#425C6B", "#12699B", "#CA5A28"


def make():
    families = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ["Microsoft YaHei","Noto Sans CJK SC","SimHei"] if f in families)
    plt.rcParams.update({"font.family":family, "font.size":11, "text.color":INK, "axes.labelcolor":BODY,
                         "xtick.color":BODY,"ytick.color":BODY, "axes.unicode_minus":False})
    df = pd.read_csv(OUT/"trace.csv",encoding="utf-8")
    phase = pd.read_csv(OUT/"period_check.csv",encoding="utf-8").set_index("tag").loc[TAGS]
    fig,axes = plt.subplots(1,2,figsize=(13,5.9),dpi=155)
    fig.subplots_adjust(left=.066,right=.976,top=.71,bottom=.232,wspace=.34)
    fig.text(.043,.91,"两种检测依据在单张图上为何失效",fontsize=20,weight="bold")
    fig.text(.044,.84,"MSTAR  线性幅度图     /     ResNet18     /     以下分析使用成对原图，仅用于解释分数变化。",fontsize=11,color=BODY)
    ax, b = axes
    for a in axes:
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=7,labelsize=10)
        a.set_axisbelow(True)
    ax.text(0,1.1,"方向导数法的分数起初上升，随后分化",weight="bold",size=13,transform=ax.transAxes)
    ax.grid(axis="y",color="#E0E8EB")
    ax.axhline(0,color="#7E959F",lw=1.1)
    for tag,color,label in (("pgd_4_255",AMBER,"PGD 4/255"),("cw",BLUE,"CW")):
        t = df[df.tag==tag]
        ax.plot(t.fraction,t["mean"],lw=2.7,color=color,marker="o",markersize=3.9)
        value = t["mean"].iloc[-1]
        ax.text(1.035,value,label+"\n"+f"{value:+.2f}",ha="left",va="center",fontsize=10,color=color,weight="bold")
    ax.set(ylim=(-5.4,1.45),xlim=(-.01,1.27),yticks=np.arange(-5,2),xticks=[0,.25,.5,.75,1],
           xticklabels=["原图","25%","50%","75%","受扰图"])
    ax.set_xlabel("从原图沿直线走到受扰图的比例",labelpad=10)
    ax.text(0,-.32,"纵轴为相对原图的平均变化，以拟合分数的标准差为单位。",color=BODY,fontsize=9.5,transform=ax.transAxes)
    ax.text(0,-.40,"两条曲线使用共同成功的 1,825 张底图。",color=BODY,fontsize=9.5,transform=ax.transAxes)
    b.text(0,1.1,"周期信号在叠入图像后减弱",weight="bold",size=13,transform=b.transAxes)
    y = np.arange(len(phase))
    b.barh(y-.18,phase.isolated_mean_sd,.32,color="#92B6CA",label="扰动单独贡献")
    b.barh(y+.18,phase.total_mean_sd,.32,color=AMBER,label="整图分数变化")
    b.set(yticks=y, yticklabels=["FGSM 4","PGD 4","AA 4","FGSM 8","PGD 8","AA 8","CW","DeepFool"],
          xlim=(-.10,.82),ylim=(7.65,-.68),xticks=[0,.2,.4,.6,.8])
    b.grid(axis="x",color="#E0E8EB")
    b.axvline(0,color="#6C858F",lw=1.1)
    b.legend(frameon=False,loc="upper right",fontsize=9.5,bbox_to_anchor=(1.01,1.03))
    b.set_xlabel("平均变化量（常规正常图分数的标准差）",labelpad=10)
    b.text(0,-.32,"周期取 2。整图变化还受到原图与扰动之间交叉项的影响。",color=BODY,fontsize=9.5,transform=b.transAxes)
    b.text(0,-.40,"AA 为 AutoAttack，4 和 8 表示预算 4/255 和 8/255。",color=BODY,fontsize=9.5,transform=b.transAxes)
    fig.savefig(OUT/"单图检测失效原因.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    make()
