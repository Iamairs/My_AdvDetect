"""One figure for the mechanism and for the cost of extending the path."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = yaml.safe_load((HERE/"analysis.yaml").read_text(encoding="utf-8"))["runs"]
D = ROOT/RUNS["r098"]
DEST = D/"对比"
NET = ROOT/RUNS["r099"]
PLAIN = NET/"无网络消融"
INK,BODY,GRID = "#153248","#486174","#DDE6EC"
TEAL,BLUE,RED,PURPLE = "#00786D","#175FA9","#BA4829","#73529A"
NAME = "单张图的细节变化与对抗检测"


def table(d,name="summary"):
    with (d/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    DEST.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "text.color":INK,"xtick.color":BODY,"ytick.color":BODY})
    fig = plt.figure(figsize=(15.6,10),facecolor="white")
    fig.text(.039,.942,"改变局部细节后，直接攻击与迁移攻击的表现差异很大",fontsize=21.7,weight="bold")
    fig.text(.040,.898,"MSTAR  ·  冻结 ResNet18  ·  15° 第 2 折       直接八项共 5,792 张次，VGG19 和 ViT-Tiny 来源的迁移样本各 1,546 和 796 张次。",fontsize=12,color=BODY)
    fig.text(.04,.836,"三位置标准化版的特征偏移有多大？",fontsize=15.2,weight="bold")
    fig.text(.04,.803,"只看特征偏移，未校正车型。虚线为 17° 校准的固定阈值。",fontsize=10.5,color=BODY)
    ref = next(r for r in table(PLAIN,"normal") if r["method"]=="scaled_uncentered_3"
               and r["group"]=="normal")
    which = [("normal","常规正常图",BODY),("noise_8","普通均匀噪声",BODY),
             ("pgd_8_255","直接 PGD",TEAL),("cw","直接 CW",TEAL),
             ("deepfool","直接 DeepFool",TEAL),("vgg19__pgd_8_255","VGG19 迁移",BLUE),
             ("vit_tiny_patch16__pgd_8_255","ViT-Tiny 迁移",BLUE)]
    ax = fig.add_axes([.143,.507,.293,.254])
    ax.spines[:].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(.39,220)
    ax.set_ylim(-.65,6.55)
    ax.set_yticks(np.arange(7),[v[1] for v in which][::-1])
    ax.set_xticks([.5,1,3,10,30,80],["0.5","1","3","10","30","80"])
    ax.minorticks_off()
    ax.axvline(float(ref["fixed_cut"]),ls="--",color=RED,lw=1.5)
    ax.grid(axis="x",color=GRID)
    ax.tick_params(length=0,pad=6,labelsize=10.7)
    for i,(key,label,color) in enumerate(which):
        with np.load(PLAIN/"方向分析"/(key+".npz"),allow_pickle=False) as z:
            left,center,right = np.quantile(z["scaled"][:,3],[.1,.5,.9])
        y = 6-i
        ax.plot([left,right],[y,y],color=color,lw=3,alpha=.42)
        ax.scatter([center],[y],s=55,color=color,zorder=4)
        ax.text(92,y,f"{center:.2f}",color=color,va="center",fontsize=10.7,weight="bold")
    fig.text(.04,.445,"横轴为对数刻度。点与线表示中位数和第 10 到 90 百分位。三组 PGD 均为 8/255。",fontsize=10.2,color=BODY)
    fig.text(.512,.836,"从 3 个位置增加到 21 个，迁移检出率上升",fontsize=15.2,weight="bold")
    fig.text(.512,.803,"正常图逐项标准化，按各位置预测车型校正。单位为 %。",fontsize=10.5,color=BODY)
    data = {}
    for d in (D,NET,PLAIN):
        for r in table(d):
            data[r["method"],r["source"],r["conditions"]] = r

    def values(key):
        a = data[key,"resnet18","eight"]
        t = [data[key,m,"six"]["tpr5"] for m in ("vgg19","vit_tiny_patch16")]
        return np.array([a["auroc"],a["tpr5"],*t,a["fixed_fpr"],a["external_fpr"]],float)*100
    ax = fig.add_axes([.627,.507,.329,.253])
    ax.spines[:].set_visible(False)
    ax.set_xlim(-2,113)
    ax.set_ylim(-.54,3.65)
    ax.set_xticks([0,20,40,60,80,100])
    ax.set_yticks([3,2,1,0],["VGG19 迁移","ViT-Tiny 迁移","固定误报","未见车误报"])
    ax.tick_params(length=0,pad=7,labelsize=10.7)
    ax.grid(axis="x",color=GRID)
    x,y = values("scaled_3"),values("scaled_21")
    for i in range(2,6):
        col = BLUE if i<=3 else RED
        ax.plot([x[i],y[i]],[5-i,5-i],lw=2.25,color=col)
        ax.scatter([x[i]],[5-i],color="white",edgecolor=col,linewidth=1.9,s=60,zorder=3)
        ax.scatter([y[i]],[5-i],color=col,s=57,zorder=4)
        ax.text(57,5-i,f"{x[i]:.2f} → {y[i]:.2f}   (+{y[i]-x[i]:.2f})",va="center",color=col,
                fontsize=10.5,weight="bold",backgroundcolor="white")
    fig.text(.512,.445,"空心点为 3 个位置，实心点为 21 个位置。括号内为增加的百分点。",fontsize=10.2,color=BODY)
    fig.text(.040,.380,"直接检出率已接近上限，选方法还要看迁移和误报",fontsize=15.2,weight="bold")
    panel = fig.add_axes([.04,.106,.921,.247])
    panel.axis("off")
    panel.set_xlim(0,1)
    panel.set_ylim(-.6,5.6)
    labels = ["方法","计算次数","直接 AUROC","直接 TPR@5%","VGG19 迁移","ViT-Tiny 迁移","固定误报","未见车误报"]
    positions = [.007,.208,.315,.445,.585,.715,.84,.95]
    for j,(x,label) in enumerate(zip(positions,labels)):
        panel.text(x,5.1,label,fontsize=10.8,color=BODY,ha="left" if j==0 else "center",va="center")
    for i,(k,name,cost) in enumerate([("md_signed","原图马氏距离",1),("scaled_3","逐项标准化",3),
                                     ("scaled_21","逐项标准化",21),("deviation_3","可逆网络",3),
                                     ("deviation_21","可逆网络",21)]):
        y = 4-i
        if i==1:
            panel.axhspan(y-.48,y+.48,color="#EFF8F5")
        panel.axhline(y+.5,color=GRID,lw=.9)
        panel.text(positions[0],y,name,fontsize=11.2,va="center")
        panel.text(positions[1],y,str(cost),fontsize=11.2,va="center",ha="center")
        for j,(x,val) in enumerate(zip(positions[2:],values(k))):
            panel.text(x,y,f"{val:.2f}%",ha="center",va="center",fontsize=11.1,
                       color=[INK,TEAL,BLUE,BLUE,RED,RED][j],weight="bold" if j in [1,4] else "normal")
    fig.text(.04,.066,"迁移列是六项 TPR@5%。直接八项再加入 CW 和 DeepFool。每个条件等权。TPR@5% 均误报 40/818 张，固定阈值用 409 张 17° 图像校准。",fontsize=10.9,color=BODY)
    fig.text(.04,.029,"左图为校正之前的距离，右图与表格中的路径读数均按预测车型校正。逐项标准化为事后消融。未见车 1,013 张，未进行自适应评测。",fontsize=10.7,color=BODY)
    fig.savefig(DEST/(NAME+".png"),dpi=180)
    plt.close(fig)
    with Image.open(DEST/(NAME+".png")) as im:
        im.convert("RGB").resize((1560,1000),Image.Resampling.LANCZOS).save(DEST/(NAME+"_预览.png"))


if __name__ == "__main__":
    main()
