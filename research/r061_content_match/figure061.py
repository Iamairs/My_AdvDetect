"""Display the two different comparisons, using frozen scores only."""
from pathlib import Path
import os

import yaml
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))["output"]
REPORT = OUT/"network"/"report"
os.environ.setdefault("MPLCONFIGDIR", str(OUT/"plot_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

INK = "#132e42"
SUB = "#425b69"
LIGHT = "#dbe4e7"
TEAL = "#00786b"
RUST = "#bd4b26"
WASH = "#f3f7f8"
METHODS = ["plain_bce","conditional_bce","plain_rank","conditional_rank","share"]
LABELS = ["普通卷积","条件卷积","普通卷积 + 交换监督","条件卷积 + 交换监督","旧卷积参数响应"]


def main():
    same=pd.read_csv(REPORT/"same_inputs.csv",encoding="utf-8")
    s=same[same.rule=="equal_fpr"]
    matched=s.groupby("method")[["direct","transfer"]].mean().loc[METHODS]
    n=s.n.unique().item()
    noises=["normal","gaussian4","speckle"]
    ds=OUT/"network"/"scores"
    inputs={tag:dict(np.load(ds/(tag+".npz"),allow_pickle=False)) for tag in noises}
    norm=inputs["normal"]
    na=len(norm["ids"])
    num=int(np.floor(yaml.safe_load((HERE/"network.yaml").read_text(encoding="utf-8"))["eval"]["alpha"]*na))
    def group(m):
        keys=[k for k in norm if k==m or k.startswith(m+"_")]
        cuts=[np.sort(norm[k])[-1-num] for k in keys]
        assert all(int((norm[k]>t).sum())==num for k,t in zip(keys,cuts))
        return [np.mean([(inputs[tag][k]>v).mean() for k,v in zip(keys,cuts)]) for tag in noises[1:]]
    nuisance=np.array([group(k) for k in METHODS])
    matched=matched.to_numpy()/n
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"text.color":INK,"font.size":11})
    fig=plt.figure(figsize=(14,7.8),facecolor="white")
    def text(x,y,t,size=11,color=INK,**kw):
        fig.text(x,y,t,ha=kw.pop("ha","left"),va="center",fontsize=size,color=color,**kw)
    def line(x1,y1,x2,y2,color=LIGHT,weight=1):
        fig.add_artist(Line2D([x1,x2],[y1,y2],lw=weight,color=color,transform=fig.transFigure))
    def legend(x,y,c,txt):
        text(x,y,"●",13,c)
        text(x+.019,y,txt,11,SUB)
    text(.042,.935,"换了扰动来源，单图网络漏掉了大部分迁移样本",22,weight="bold")
    text(.043,.869,f"MSTAR 线性幅度图   /   冻结 ResNet18   /   各方法普通图误报统一为 {num} / {na}    ·    探索性比较",12,SUB)
    line(.042,.817,.96,.817)
    text(.253,.755,f"同一批 {n} 张底图上的检出率",14,weight="bold")
    text(.641,.755,"普通图加噪后的误报率",14,weight="bold")
    legend(.254,.7,TEAL,"ResNet18 来源")
    legend(.408,.7,RUST,"VGG19 来源")
    legend(.642,.7,TEAL,"加性高斯噪声")
    legend(.797,.7,RUST,"乘性高斯噪声")
    chart_top=.65
    rowh=.091
    for i,label in enumerate(LABELS):
        mid=chart_top-(i+.5)*rowh
        text(.043,mid,label,11.5,INK,weight="bold" if i==3 else "normal")
        if i==4:
            line(.043,mid+rowh/2,.96,mid+rowh/2,LIGHT,1.3)
        for offset,scale,data in [(.254,1.,matched),(.642,.5,nuisance)]:
            for j,color in enumerate([TEAL,RUST]):
                x=offset
                y=mid+(.016 if j==0 else -.016)
                v=data[i,j]
                width=.235*v/scale
                line(x,y,x+.235,y,WASH,6)
                line(x,y,x+width,y,color,6)
                text(offset+.3,y,f"{v*100:.1f}%",10.7,color,ha="right",weight="bold")
    for off,cap in [(.254,100),(.642,50)]:
        for i in (0,1,2):
            text(off+.235*i/2,.174,f"{cap*i//2}%",9.5,SUB,ha="center")
    line(.043,.137,.96,.137)
    text(.043,.093,"左图仅含两种来源都使 ResNet18 由对变错的底图。右图加性噪声标准差为 4/255，乘性噪声相对标准差为 10%。",10.3,SUB)
    text(.043,.05,"神经网络取三次训练的平均检出率或误报率。统一误报的阈值由留出检查集回看得到，不能作为独立校准结果。",10.3,SUB)
    path=OUT/"单图检测对照.png"
    fig.savefig(path,dpi=160)
    plt.close(fig)
    with Image.open(path) as im:
        im.thumbnail((1120,700))
        im.save(OUT/"preview.png")


if __name__=="__main__":
    main()
