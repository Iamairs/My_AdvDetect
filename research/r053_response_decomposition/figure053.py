"""Read-only plots for original thresholds and the DeepFool conditioning check."""
import numpy as np

from common053 import OUT, csv, require
from confirm053 import load, positions
from errors053 import load as costs
from report053 import BASE, PRIMARY, retained
from figure051 import fonts, plt, PercentFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

INK, SUB, GRID="#152F3D", "#465E70", "#DCE5EA"
BLUE, TEAL, OCHRE="#4E6D90","#007A72","#C05D21"
KEYS=[(BASE,"卷积参数响应占比",BLUE),(PRIMARY,"结合分类分差后的相对响应",TEAL),
      ("gap","只看分类分差",OCHRE)]


def plain(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8,labelsize=10)
    ax.spines[:].set_visible(False)


def groups(ax,labels,values,top,ticks):
    y=np.arange(len(labels))
    plain(ax)
    ax.set(xlim=(0,top*1.175),ylim=(len(y)-.46,-.45),yticks=y,yticklabels=labels,xticks=ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis="x",color=GRID,lw=.8)
    for i in range(len(y)-1):
        ax.axhline(i+.5,lw=.8,color=GRID)
    for i,(key,_,color) in enumerate(KEYS):
        numbers=100*np.array(values[key])
        pos=y+(i-1)*.238
        ax.barh(pos,numbers,height=.167,color=color)
        for u,q in zip(pos,numbers):
            ax.text(q+.015*top,u,f"{q:.1f}%",va="center",fontsize=10,
                    color=TEAL if i==1 else INK,weight="bold" if i==1 else "normal",
                    bbox=dict(facecolor="white",edgecolor="none",pad=.2))


def performance():
    r=csv("complete/summary").set_index("method")
    err=csv("complete/controls")
    g=err[(err.group=="all")&(err.outcome=="wrong")].set_index(["method","tag"])
    a={k:r.loc[k,["six","cw","deepfool","tpr"]].to_numpy() for k,_,_ in KEYS}
    b={k:[r.loc[k,"normal"],r.loc[k,"external"],g.loc[(k,"normal"),"rate"],
          g.loc[(k,"external"),"rate"]] for k,_,_ in KEYS}
    fig,(left,right)=plt.subplots(1,2,figsize=(14,7.65),dpi=150)
    fig.subplots_adjust(left=.13,right=.975,top=.70,bottom=.164,wspace=.48)
    fig.text(.035,.923,"分类分差补上了大多数 CW 漏检，也更容易误报自然错分图",
             fontsize=18.5,color=INK,weight="bold")
    fig.text(.036,.866,"MSTAR   /   ResNet18　　 用 811 张正常图分别校准到 5% 目标误报率，再对第 2 折全部可用图像打分。",
             color=SUB,fontsize=11)
    fig.legend(handles=[Patch(color=c,label=q) for _,q,c in KEYS],ncol=3,loc="upper left",
               bbox_to_anchor=(.028,.843),frameon=False,fontsize=11,handlelength=1.2,columnspacing=2.3)
    left.text(0,1.05,"攻击成功样本的检出率",size=13,weight="bold",transform=left.transAxes)
    right.text(0,1.05,"无攻击图像的误报率",size=13,weight="bold",transform=right.transAxes)
    groups(left,["前六项平均","CW\n604 次","DeepFool\n499 次","八项平均"],a,100,[0,25,50,75,100])
    groups(right,["普通图  818 张","未见车  1,013 张","普通图中错分\n27 张",
                  "未见车中错分\n123 张"],b,70,[0,20,40,60])
    fig.text(.036,.061,"前六项为 FGSM、PGD 和 AutoAttack 在 4/255 与 8/255 下的结果。八项加入 CW 和 DeepFool，各条件等权，底图有重复。",color=SUB,fontsize=10)
    fig.text(.036,.025,"右图下两组分别取自上两组。未见车辆只有无攻击图像。阈值、分数和模型均固定，所有结果为探索性评价。",color=SUB,fontsize=10)
    fig.savefig(OUT/"卷积响应与分类分差.png")
    plt.close(fig)


def curve(ax,values,color):
    x=np.sort(values)
    lo,hi=ax.get_xlim()
    y=100*np.arange(len(x)+1)/len(x)
    ax.step(np.r_[min(lo,x[0]),x,max(hi,x[-1])],np.r_[y,100.],where="post",color=color,linewidth=2.15)


def selection():
    n,a,b=[load(tag) for tag in ("normal","deepfool","q8_deepfool")]
    ok=retained(n,a,positions(n["ids"],a["ids"]))
    restored=ok&(b["pred"]==b["label"])
    common=ok&~restored
    s=csv("complete/summary").set_index("method")
    limit=s.loc[BASE,"threshold"]
    t=s.loc[PRIMARY,"threshold"]
    fig,(left,right)=plt.subplots(1,2,figsize=(13.7,6.9),dpi=150)
    fig.subplots_adjust(left=.091,right=.956,top=.68,bottom=.253,wspace=.27)
    fig.text(.036,.916,"DeepFool 中，取整后恢复正确的样本在取整前大多接近平手",
             color=INK,fontsize=18,weight="bold")
    fig.text(.037,.854,"第 2 折中复算仍错分的 494 张图。按 8 位量化后是否仍然错分分组，两幅图都用量化前的读数。",
             color=SUB,fontsize=11)
    for ax in (left,right):
        plain(ax)
        ax.set(ylim=(-1,102),yticks=[0,25,50,75,100])
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid(axis="y",color=GRID,lw=.85)
    left.set(xlim=(.25,1.75),xticks=[.25,.5,.75,1.,1.25,1.5,1.75])
    right.set_xscale("log")
    right.set(xlim=(.00002,20))
    right.set_xticks([.0001,.001,.01,.1,1.,10.],["0.0001","0.001","0.01","0.1","1","10"])
    right.minorticks_off()
    left.set_ylabel("不超过横轴数值的样本比例",fontsize=10,labelpad=9)
    left.text(0,1.073,"原参数占比和报警阈值的比值",transform=left.transAxes,weight="bold",fontsize=12.3)
    right.text(0,1.073,"第一名与第二名的得分差（对数坐标）",transform=right.transAxes,weight="bold",fontsize=12.3)
    left.axvline(1,color=SUB,ls=(0,(3,3)),lw=1.05)
    right.axvline(.5,color=SUB,ls=(0,(3,3)),lw=1.05)
    lines=[]
    for mask,col,name in [(restored,TEAL,"量化后恢复正确"),(common,OCHRE,"量化后仍然错分")]:
        curve(left,a[BASE][mask]/limit,col)
        curve(right,-a["gap"][mask],col)
        h=(a[PRIMARY][mask]>t).sum()
        label=f"{name}　{mask.sum()} 张，量化前新分数检出 {h} 张（{h/mask.sum():.1%}）"
        lines.append(Line2D([],[],color=col,lw=2.5,label=label))
    fig.legend(handles=lines,ncol=2,frameon=False,loc="upper left",bbox_to_anchor=(.028,.828),
               fontsize=10.5,handlelength=1.7,columnspacing=2.2)
    left.text(.5,-.225,"虚线为原占比的报警阈值",transform=left.transAxes,ha="center",fontsize=10.5,color=SUB)
    right.text(.5,-.225,"虚线标出分差 0.5，仅用于解释",transform=right.transAxes,ha="center",fontsize=10.5,color=SUB)
    require((restored|common).sum()==ok.sum(),"conditioning")
    med=np.median(-a["gap"][restored]),np.median(-a["gap"][common])
    fig.text(.037,.078,f"两组原参数占比分布接近。量化后恢复正确的一组，原始分差中位数为 {med[0]:.4f}，仍然错分的一组为 {med[1]:.2f}。",
             fontsize=10.5,color=SUB)
    fig.text(.037,.035,"取整只用于分组检查。新分数检测单张图时不需要原图，也无需先把图像量化。",fontsize=10.5,color=SUB)
    fig.savefig(OUT/"DeepFool量化前的两组样本.png")
    plt.close(fig)


def disagreement():
    raw=csv("errors/counts")
    tab=raw[(raw.scheme=="same_count")&raw.method.isin(["disagreement","gap"])].set_index(
        ["tag","subset","method"])
    methods=[("disagreement","参数响应与原分类器选了不同的类",TEAL),("gap","第一名与第二名的分差很小",BLUE)]
    cells=[("normal","correct","普通图，分类正确"),("normal","wrong","普通图，自然错分"),
           ("external","all","未见车辆"),("deepfool","still","DeepFool，仍错分"),
           ("deepfool","common","其中取整后仍错分")]
    fig,(left,right)=plt.subplots(1,2,figsize=(14.7,7.36),dpi=145)
    fig.subplots_adjust(left=.159,right=.963,top=.684,bottom=.215,wspace=.335)
    fig.text(.031,.921,"参数响应能提示分类出错，普通图的自然错分也会触发报警",
             fontsize=18.5,color=INK,weight="bold")
    fig.text(.032,.859,"MSTAR   /   ResNet18　　第 2 折全量复核。两条规则在 811 张校准图中都报了 10 张，以下读数均在图像取整前计算。",
             fontsize=10.8,color=SUB)
    plain(left)
    plain(right)
    left.text(0,1.08,"两条规则分别报了多少张",size=12.7,weight="bold",transform=left.transAxes)
    right.text(0,1.08,"两类错分的代价比分布接近",size=12.7,weight="bold",transform=right.transAxes)
    pos=np.arange(len(cells))
    left.set(ylim=(len(cells)-.45,-.51),xlim=(0,108),yticks=pos,yticklabels=[d[2] for d in cells],
             xticks=[0,20,40,60,80,100])
    left.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    left.grid(axis="x",color=GRID,lw=.8)
    for i in range(len(cells)-1):
        left.axhline(i+.5,lw=.7,color=GRID)
    for j,(key,_,color) in enumerate(methods):
        for i,(t,group,_) in enumerate(cells):
            d=tab.loc[(t,group,key)]
            y=i+(j-.5)*.274
            left.barh(y,d.rate*100,height=.195,color=color)
            left.text(d.rate*100+1.7,y,f"{int(d.hits)}/{int(d.n):,}",size=10.2,va="center",color=INK,
                      bbox=dict(facecolor="white",edgecolor="none",pad=.2))
    left.legend(handles=[Patch(color=c,label=q) for _,q,c in methods],frameon=False,fontsize=9.3,
                loc="lower left",bbox_to_anchor=(-.025,1.139),handlelength=1.15,
                borderaxespad=0,ncol=2,columnspacing=1.1)
    a=load("deepfool")
    n=load("normal")
    ix=positions(n["ids"],a["ids"])
    valid=retained(n,a,ix)
    nc=costs("normal")["disagreement"][ix]
    dc=costs("deepfool")["disagreement"][valid]
    err=n["pred"][ix]!=n["label"][ix]
    series=[("正常且分对",nc[~err],BLUE),("自然错分",nc[err],OCHRE),("DeepFool",dc,TEAL)]
    right.set(ylim=(-1,101),yticks=[0,25,50,75,100],xlim=(.5,1.42),xticks=[.5,.7,.9,1.,1.1,1.3])
    right.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    right.set_ylabel("累计样本比例",labelpad=6,fontsize=10)
    right.grid(axis="y",color=GRID,lw=.8)
    for label,values,color in series:
        curve(right,values,color)
    right.axvline(1,linestyle=(0,(3,3)),lw=1.2,color=SUB)
    right.legend(handles=[Line2D([],[],color=c,lw=2,label=f"{label}  {len(v)} 张")
                          for label,v,c in series],frameon=False,fontsize=9.3,
                 loc="lower left",bbox_to_anchor=(-.018,1.139),ncol=3,columnspacing=1.1,
                 handlelength=1.45,borderaxespad=0)
    right.set_xlabel("预测类代价除以最小的其他类别代价，大于 1 即报警",fontsize=10.4,labelpad=9)
    sep=csv("errors/separation")
    f=sep[(sep.tag=="deepfool")&(sep.subset=="still")&(sep.method=="disagreement")].set_index("outcome")
    all_n=f.loc["covered"]
    bad=f.loc["covered_wrong"]
    fig.text(.032,.072,f"右图只用 DeepFool 覆盖的 {int(all_n.negative)} 张底图。把所有底图当作负例，代价比的 AUROC 为 {all_n.auroc:.2%}。只保留其中 {int(bad.negative)} 张自然错分图，AUROC 为 {bad.auroc:.2%}。",
             fontsize=10.3,color=SUB)
    fig.text(.032,.031,"自然错分图来自 19 个场景，车型分布很不均匀。左图最后一组是上一组的子集，未见车辆只有无攻击图像。",
             fontsize=10.3,color=SUB)
    fig.savefig(OUT/"参数响应与自然错分.png")
    plt.close(fig)


def natural():
    """Keep the same natural-error references for each of the eight conditions."""
    from natural053 import SPEC
    first = csv("errors/natural")
    first = first[(first.method == BASE) & (first.match == "all")].set_index(["tag", "reference"])
    last = csv("errors/separation")
    last = last[(last.method == BASE) & (last.subset == "still") &
                (last.outcome == "wrong")].set_index(["tag", "reference"])
    tags = SPEC["tags"] + ["cw", "deepfool"]
    labels = ["FGSM   4/255", "PGD   4/255", "AutoAttack   4/255", "FGSM   8/255",
              "PGD   8/255", "AutoAttack   8/255", "CW", "DeepFool"]
    fig, ax = plt.subplots(figsize=(12.7, 7.25), dpi=145)
    fig.subplots_adjust(left=.221, right=.748, top=.745, bottom=.20)
    fig.text(.033, .918, "只和自然错分图比较，卷积参数响应仍能区分前六组受扰图",
             color=INK, fontsize=17.5, weight="bold")
    fig.text(.034, .853, "MSTAR   /   ResNet18　　同一个响应占比分数。只计原图分对、受扰后复算仍分错的样本。数字为 AUROC。",
             color=SUB, fontsize=10.8)
    plain(ax)
    y = np.arange(len(labels))
    ax.set(xlim=(40, 101.5), ylim=(7.55, -.55), yticks=y, yticklabels=labels,
           xticks=[40, 50, 60, 70, 80, 90, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=GRID, lw=.75)
    ax.axvline(50, color=SUB, ls=(0, (3, 3)), lw=1.15)
    ax.axhspan(5.5, 7.55, color="#F5F7FA", zorder=-2)
    ax.axhline(2.5, color=GRID, lw=.8)
    ax.axhline(5.5, color=GRID, lw=.8)
    ax.text(-.027, 1.055, "受扰图", transform=ax.transAxes, color=SUB, ha="right", size=10)
    ax.text(.01, 1.055, "虚线表示随机排序", transform=ax.transAxes, color=SUB, size=10)
    for j, (ref, name, color, marker) in enumerate([
            ("normal", "普通图中错分", TEAL, "o"), ("external", "未见车中错分", OCHRE, "s")]):
        col = 1.102 + .209 * j
        sizes = [first.loc[t, ref].errors for t in tags[:6]] + [last.loc[t, ref].negative for t in tags[6:]]
        require(len(set(sizes)) == 1, "common negative group")
        ax.text(col, 1.049, f"{name}\n{int(sizes[0])} 张", color=color, fontsize=10.4,
                transform=ax.transAxes, weight="bold", ha="center", linespacing=1.45)
        values = [first.loc[t, ref].auc for t in tags[:6]] + [last.loc[t, ref].auroc for t in tags[6:]]
        ax.scatter(100 * np.array(values), y + (j - .5) * .31, color=color, marker=marker,
                   s=39, linewidth=0, zorder=3)
        for i, q in enumerate(values):
            ax.text(col, i, f"{q:.2%}", color=color, ha="center", va="center", size=10.8,
                    transform=ax.get_yaxis_transform())
    fig.text(.034, .078, "前六组共有 4,694 次错分，部分底图重复使用。CW 为 604 次，DeepFool 为 494 次。所有行都与右上方的两批图分别比较。",
             color=SUB, fontsize=10.2)
    fig.text(.034, .034, "未见车辆只提供自然错分对照。这个比较不能说明换车后受扰图的检出率。图中没有用分类分差，也没有重新选择阈值。",
             color=SUB, fontsize=10.2)
    fig.savefig(OUT / "只和自然错分比较.png")
    plt.close(fig)


if __name__=="__main__":
    fonts()
    performance()
    selection()
    disagreement()
    natural()
