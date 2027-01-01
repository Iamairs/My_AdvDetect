"""Single, aligned scientific figure from the locked MSTAR screens."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]/yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))["output"]
INK, MUTED, GRID = "#172F42","#506776","#DCE6EA"
BLUE,RED,TEAL,VIOLET = "#1768B2","#B94526","#007B6E","#734C9A"
NAME = "局部细节变化与检出率"


def rows(path):
    with (DEST/(path+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "text.color":INK,"ytick.color":MUTED,"xtick.color":MUTED})
    rel = rows("解释分析/relative")
    summary = {(r["method"],r["source"],r["conditions"]):r for r in rows("summary")}
    fig = plt.figure(figsize=(15.8,10.1),facecolor="white")
    fig.text(.040,.945,"改变局部细节后，哪些误判更容易检出？",size=22,weight="bold")
    fig.text(.041,.902,"MSTAR  ·  冻结 ResNet18  ·  第 2 折      每个角度各算正、反两个端点。横轴表示细节坐标的转角，与目标方位无关。",size=12,color=MUTED)

    def panel(left,name,subtitle,ylim,ticks,unit):
        fig.text(left,.836,name,fontsize=15,weight="bold")
        fig.text(left,.800,subtitle,fontsize=10.7,color=MUTED)
        ax = fig.add_axes([left+.035,.54,.389,.229])
        ax.spines[:].set_visible(False)
        ax.set_xlim(-.12,4.36)
        ax.set_xticks(range(4),["22.5°","45°","67.5°","90°"])
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks,[str(t)+unit for t in ticks])
        ax.grid(axis="y",color=GRID,lw=.9)
        ax.tick_params(length=0,pad=7,labelsize=10)
        return ax

    left = panel(.041,"正常图高分尾部相对收窄","每一步用正常图中位数作单位，实线为该组中位数。",(.6,14.95),[1,4,7,10,13]," 倍")
    right = panel(.525,"相同误报下，CW 和 DeepFool 多检出约 15 至 18 个百分点","均只依据特征变化，不按改判切换类别中心。",(46,104),[50,60,70,80,90,100],"%")

    def draw(ax,y,color,text,offset=0,style="-",marker="o",unit="%",first=True):
        ax.plot(range(4),y,lw=2.15,marker=marker,ms=5,color=color,ls=style)
        ax.text(3.10,y[-1]+offset,text+"  "+f"{y[-1]:.2f}"+unit,color=color,fontsize=10.1,
                weight="bold",va="center")
        if first:
            ax.text(-.09,y[0]+(1.0 if ax is left else (-3.0 if color==VIOLET else 4.0)),f"{y[0]:.2f}"+unit,ha="left",
                    fontsize=9.3,color=color)

    for group,name,color,marker,dy in (("fgsm_4_255","FGSM 4/255",BLUE,"o",0),
                                        ("cw","CW",RED,"s",.55),
                                        ("deepfool","DeepFool",VIOLET,"D",-.42)):
        rr = [r for r in rel if r["group"]==group]
        draw(left,[float(r["median"]) for r in rr],color,name,dy,marker=marker,unit=" 倍",
             first=group=="fgsm_4_255")
        draw(right,[100*float(r["hit"]) for r in rr],color,name,dy*2,marker=marker)
    draw(left,[float(r["relative_cut"]) for r in rel if r["group"]=="normal"],
         TEAL,"5% 误报线",-.24,"--","^"," 倍",False)
    left.annotate("4.90 倍",xy=(0,4.90),xytext=(.12,2.04),color=TEAL,fontsize=9.5,
                  arrowprops=dict(arrowstyle="-",color=TEAL,lw=.8))
    fig.text(.041,.455,"三次计算已能取得接近全程的检出率，迁移样本仍容易漏检",fontsize=15,weight="bold")
    fig.text(.041,.418,"迁移列是六项 TPR@5%，含 FGSM、PGD 和 AutoAttack 的 4/255、8/255。直接八项再加 CW 和 DeepFool。攻击条件等权。",fontsize=11,color=MUTED)
    table = fig.add_axes([.04,.099,.92,.296])
    table.set_xlim(0,1)
    table.set_ylim(-.68,6.0)
    table.axis("off")
    methods = [("md_signed","单图马氏距离",1),("raw_rotation","直接转动，四对",9),
               ("end_4","网络变换，最远一对",3),("mean_4","网络变换，四对",9),
               ("end_center","最远一对，按预测车型校正",3),
               ("variable_center","四对，按预测车型校正",9)]
    headers = ["方法","次数","直接 AUROC","直接 TPR@5%","VGG19 迁移","ViT-Tiny 迁移","固定误报","未见车误报"]
    xs = [.006,.218,.302,.431,.568,.701,.83,.943]
    for j,(x,title) in enumerate(zip(xs,headers)):
        table.text(x,5.65,title,color=MUTED,fontsize=10.65,ha="left" if j==0 else "center",va="center")
    for i,(k,label,cost) in enumerate(methods):
        y = 4.84-i
        direct = summary[k,"resnet18","eight"]
        transfer = [summary[k,m,"six"]["tpr5"] for m in ("vgg19","vit_tiny_patch16")]
        vals = [direct["auroc"],direct["tpr5"],*transfer,direct["fixed_fpr"],direct["external_fpr"]]
        table.axhline(y+.49,lw=.8,color=GRID)
        if k=="end_center":
            table.axhspan(y-.49,y+.49,color="#EFF7F5",zorder=-1)
        table.text(xs[0],y,label,fontsize=10.9,va="center")
        table.text(xs[1],y,str(cost),ha="center",va="center",fontsize=11.5)
        for j,(x,value) in enumerate(zip(xs[2:],vals)):
            color = [INK,TEAL,BLUE,BLUE,RED,RED][j]
            if j in [1,2,3,4,5]:
                table.barh(y,float(value)*.053,left=x-.058,height=.125,color=color,alpha=.68)
                x += .022
            table.text(x,y,f"{float(value)*100:.2f}%",fontsize=10.8,va="center",ha="center",
                       weight="bold" if j==1 else "normal",color=color)
    fig.text(.041,.059,"TPR@5% 对应 818 张 15° 正常图中误报 40 张。固定误报使用 409 张 17° 校准图给出的阈值。未见车共 1,013 张。",fontsize=10.6,color=MUTED)
    fig.text(.041,.027,"仅评估已有的非自适应成功误判。每种检测器独立校准，所有变化都从同一张待测图产生。",fontsize=10.4,color=MUTED)
    fig.savefig(DEST/(NAME+".png"),dpi=190)
    plt.close(fig)
    with Image.open(DEST/(NAME+".png")) as im:
        im.convert("RGB").resize((1580,1010),Image.Resampling.LANCZOS).save(DEST/(NAME+"_预览.png"))


if __name__ == "__main__":
    main()
