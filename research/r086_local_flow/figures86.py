"""Plots of the frozen operating point, with reference cohorts and matched protocols."""
from pathlib import Path
import csv
import json
import yaml

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))["output"]
INK="#142D40"
NAVY="#2D5BA3"
GREEN="#007C69"
ORANGE="#BB562F"
MUTED="#486372"
GRAY="#6A8197"
PALE="#E0E8EA"
RED="#B74639"
FONT=next(n for n in ("Microsoft YaHei","Noto Sans CJK SC","SimHei")
          if n in {f.name for f in font_manager.fontManager.ttflist})
mpl.rcParams.update({"font.family":FONT,"text.color":INK,"font.size":11.3,"axes.unicode_minus":False,
                     "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,
                     "figure.facecolor":"#FFFFFF","axes.facecolor":"#FFFFFF","axes.edgecolor":PALE})


def rows(path):
    with (OUT/path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=175)
    fig.savefig(OUT/(name+"_预览.png"),dpi=88)
    plt.close(fig)


def distribution():
    spec=json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    labels=[("cal17","17°  校准图"),("normal","15°  常规图"),("external","15°  未见车"),
            ("noise_8","普通均匀噪声"),("cw","CW"),("deepfool","DeepFool"),
            ("pgd_8_255","PGD   直接"),("vgg19__pgd_8_255","PGD   VGG19 迁移"),
            ("vit_tiny_patch16__pgd_8_255","PGD   ViT-Tiny 迁移")]
    fig=plt.figure(figsize=(13.2,8.65))
    fig.text(.049,.931,"同图重采样降低了正常误报，但部分迁移样本也落回阈值内",weight="bold",size=20.5)
    fig.text(.049,.879,"MSTAR   /   ResNet18     各方法都用 17° 正常图定线。横轴为对数刻度，表示分数与阈值之比，大于 1 时报警。",size=12,color=MUTED)
    ax=fig.add_axes([.235,.187,.505,.593])
    ax.spines[:].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(.065,1200)
    ax.set_ylim(-.63,len(labels)-.37)
    ax.set_yticks([])
    ax.set_xticks([.1,.3,1,3,10,30,100,300,1000],["0.1","0.3","1","3","10","30","100","300","1,000"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x",length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=PALE,lw=.68)
    ax.axvline(1,ls=(0,(3,3)),color=ORANGE,lw=1.6,zorder=2)
    fy=ax.get_yaxis_transform()
    for y in (4.5,2.5):
        ax.plot([-.37,1.42],[y,y],transform=fy,clip_on=False,color=PALE,lw=.9)
    for x,heading,c in ((-.359,"输入",MUTED),(-.037,"张数",MUTED),(1.137,"原条件流",NAVY),(1.342,"重采样后",GREEN)):
        ax.text(x,len(labels)-.01,heading,transform=fy,ha="left" if x<-.1 else ("right" if x<0 else "center"),
                va="center",size=11.3,color=c,weight="bold",clip_on=False)
    ax.text(1,len(labels)-.01,"阈值",ha="center",va="center",color=ORANGE,weight="bold",clip_on=False)
    for i,(key,label) in enumerate(labels):
        y=len(labels)-1-i
        with np.load(OUT/("cal17.npz" if i==0 else "scores/"+key+".npz"),allow_pickle=False) as d:
            data=d["values"]
        ax.text(-.359,y,label,ha="left",va="center",color=INK,transform=fy,size=11.8,clip_on=False)
        ax.text(-.037,y,f"{len(data):,}",ha="right",va="center",color=MUTED,transform=fy,clip_on=False)
        for method,c,dy,pos in [("transport",NAVY,.145,1.137),("local_raw",GREEN,-.145,1.342)]:
            j=spec["methods"].index(method)
            v=data[:,j]/spec["cuts"][j]
            a,q,m,w,b=np.percentile(v,[5,25,50,75,95])
            ax.plot([a,b],[y+dy]*2,color=c,lw=1.45,alpha=.65,solid_capstyle="round")
            ax.plot([q,w],[y+dy]*2,color=c,lw=6.2,solid_capstyle="round")
            ax.scatter([m],[y+dy],c=c,s=55,ec="white",lw=1.2,zorder=5)
            rate=np.mean(v>1)*100
            ax.text(pos,y,f"{rate:.2f}%",ha="center",va="center",transform=fy,color=c,clip_on=False,size=11.8)
    fig.text(.05,.096,"细线为第 5 至 95 百分位，粗线为中间 50%，圆点为中位数。右侧为实际报警率，正常图对应误报，受扰图对应检出。",color=MUTED,size=10.8)
    fig.text(.05,.05,"重采样后用神经流误差向量的同图距离。普通噪声幅度为 ±8/255，三行 PGD 均为 8/255，来源按各自成功样本计。",color=MUTED,size=10.8)
    draw(fig,"同图重采样前后的分数分布")


def methods():
    main=rows("summary.csv")
    extra=rows("contrasts/summary.csv")
    compact=rows("compact/summary.csv")
    entries=[("仅预测类马氏距离",main,"md_signed"),("仅条件流",main,"transport"),
             ("重采样＋末层特征",extra,"raw_deep"),("重采样＋减车型均值",compact,"center"),
             ("重采样＋马氏距离",compact,"ridge"),("重采样＋高斯矩阵",compact,"matrix"),
             ("重采样＋神经流",compact,"neural"),("神经流再按波动校正",main,"local_transport")]
    colors=[INK,NAVY,ORANGE]
    sources=["resnet18","vgg19","vit_tiny_patch16"]
    fig=plt.figure(figsize=(13.7,7.95))
    fig.text(.043,.923,"始终检测 ResNet18，换一个攻击来源后能检出多少？",size=21,weight="bold")
    fig.text(.043,.861,"统一比较 FGSM、PGD、AutoAttack 各两档强度，六项等权。每种方法都允许 818 张常规图中最多 40 张误报。",size=12,color=MUTED)
    ax=fig.add_axes([.244,.188,.384,.572])
    ax.spines[:].set_visible(False)
    ax.set_xlim(-1,102)
    ax.set_ylim(-.5,len(entries)-.5)
    ax.set_xticks(np.arange(0,101,20),[str(n)+"%" for n in range(0,101,20)])
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=PALE)
    ax.tick_params(axis="both",length=0,pad=7)
    tr=ax.get_yaxis_transform()
    for x,title,c in ((-.476,"读数",MUTED), (1.13,"直接",INK),(1.36,"VGG19",NAVY),(1.59,"ViT-Tiny",ORANGE),(1.79,"固定误报",GREEN)):
        ax.text(x,7.88,title,color=c,ha="left" if x<0 else "center",va="center",transform=tr,clip_on=False,weight="bold")
    for i,(name,items,key) in enumerate(entries):
        y=len(entries)-1-i
        s=[next(r for r in items if r["source"]==src and r["conditions"]=="six" and r["method"]==key) for src in sources]
        vals=[100*float(r["tpr5"]) for r in s]
        ax.text(-.476,y,name,transform=tr,ha="left",va="center",clip_on=False,size=11.7,weight="bold" if i in (5,6) else "normal")
        ax.plot([min(vals),max(vals)],[y,y],color="#CDDBE3",lw=2.5,zorder=1)
        for k,(val,c,mark) in enumerate(zip(vals,colors,["o","s","D"])):
            ax.scatter(val,y,color=c,marker=mark,ec="white",s=100,lw=.9,zorder=2)
            ax.text([1.13,1.36,1.59][k],y,f"{val:.2f}",color=c,ha="center",va="center",transform=tr,clip_on=False,size=11.7)
        ax.text(1.79,y,f"{100*float(s[0]['fixed_fpr']):.2f}",color=GREEN,ha="center",va="center",transform=tr,clip_on=False,size=11.7)
    for y in (5.5,.5):
        ax.plot([-.49,1.86],[y,y],transform=tr,color=PALE,lw=.9,clip_on=False)
    fig.text(.044,.09,"圆点、方块和菱形依次表示直接、VGG19 迁移和 ViT-Tiny 迁移的 TPR@5%，各列单位为 %。固定误报由 17° 校准线在 15° 上计算。",size=10.6,color=MUTED)
    fig.text(.044,.044,"接收模型始终是 ResNet18。三组分别有 4,694、1,546、796 张次，不含 CW 和 DeepFool。末层和两种流模型都在同一批细节版本上比较。",size=10.6,color=MUTED)
    draw(fig,"三种来源与误报对照")


if __name__=="__main__":
    distribution()
    methods()
