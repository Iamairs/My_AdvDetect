"""Draw a single diagnostic figure from the verified low-FPR operating points."""
from pathlib import Path
import os
import sys

import yaml

HERE = Path(__file__).resolve().parent
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = HERE.parents[1] / P["output"]
os.environ.setdefault("MPLCONFIGDIR", str(OUT / "plot_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from base057 import digest, read, check

INK = "#142D43"
SUB = "#476277"
GRID = "#E6EDF0"
PRIMARY = "#13716A"
ALT = "#406789"
WARN = "#A74628"


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(v for v in ["Microsoft YaHei","Noto Sans SC","SimHei"] if v in fonts)
    plt.rcParams.update({"font.family":font, "text.color":INK, "axes.unicode_minus":False})


def read_table():
    path = OUT/"report"
    fp = read(path/"verified.json")["reports"]["summary.csv"]
    check(digest(path/"summary.csv")==fp, "summary changed")
    table = pd.read_csv(path/"summary.csv",encoding="utf-8")
    table = table[table.alpha==P["evaluation"]["alpha"]]
    check((table.scan_fp==40).all() and (table.n_clean==818).all(), "common FP count")
    return table.set_index(["method","family"])


def main():
    setup()
    table = read_table()
    fig = plt.figure(figsize=(13.5,7.3),facecolor="white")
    ax = fig.add_axes((0,0,1,1))
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.axis("off")

    def text(x,y,s,size=12,weight="normal",color=INK,ha="left"):
        ax.text(x,y,s,ha=ha,va="center",fontsize=size,fontweight=weight,color=color)

    text(.04,.938,"遮挡后预测局部特征，能检出多少对抗样本？",22,"bold")
    text(.04,.872,"MSTAR 线性幅度图  /  ResNet18     ·     统一到 818 张普通图误报 40 张，比较同一批样本",13,color=SUB)
    text(.04,.762,"单图检测分数",12,"bold")
    text(.245,.806,"平均检出率  ↑",12,"bold",PRIMARY)
    text(.836,.806,"误报率  ↓",12,"bold",WARN)
    cols = [("small","4/255 三项"),("large","8/255 三项"),("pair","CW 与 DF"),
            ("eight","全部八项"),("external","未见车辆")]
    pos = [.245,.39,.535,.68,.836]
    for x,(_,name) in zip(pos,cols):
        text(x,.757,name,11,"bold",SUB)
    ax.plot([.04,.959],[.723,.723],color="#CBD9E0",lw=1)
    methods = [("occlude","直接遮挡后的分数变化"),("mean_error","与同位置平均特征的误差"),
               ("error","上下文预测误差"),("replace","预测回填后的分数变化"),
               ("ridge","跨层回归误差"),("dss","DSS 双范数 *")]
    for row,(key,name) in enumerate(methods):
        y = .665-row*.085
        color = PRIMARY if key in ("error","replace") else ALT
        if color == PRIMARY:
            ax.add_patch(Rectangle((.032,y-.0425),.937,.085,color="#F0F8F6",ec="none"))
        text(.04,y,name,11.4,"bold" if color==PRIMARY else "normal",color if color==PRIMARY else INK)
        for x,(part,_) in zip(pos,cols):
            if part == "external":
                v = table.loc[(key,"eight"),"scan_external_fp"]/P["split"]["external"]
            else:
                v = table.loc[(key,part),"scan_tpr"]
            tint = WARN if part=="external" else color
            ax.add_patch(Rectangle((x,y-.009),.065,.018,facecolor=GRID,ec="none"))
            ax.add_patch(Rectangle((x,y-.009),.065*v,.018,facecolor=tint,ec="none"))
            text(x+.128,y,f"{100*v:.2f}%",11,"bold" if part=="eight" else "normal",tint,"right")
    ax.plot([.04,.959],[.187,.187],color="#CBD9E0",lw=1)
    text(.04,.143,"每档预算包含 FGSM、PGD 和 AutoAttack。DF 指 DeepFool。八项按条件等权，合计 5,797 次成功误判。",10.5,color=SUB)
    text(.04,.099,"未见车辆只含 1,013 张正常图。此图按测试集误报数事后比较，独立校准的结果另见实验记录。",10.5,color=SUB)
    text(.04,.055,"* DSS 的逻辑回归见过五类受扰图，其余方法只用正常图拟合或直接取分。",10.5,color=SUB)
    target = OUT/"figures"/"同等误报下的检出表现.png"
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=140)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
