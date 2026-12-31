"""Single-page comparison of the interpolation path, matched controls and fixed calibration."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import yaml
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))["output"]
INK, TEXT, RULE = "#152D43", "#445F70", "#D9E4EB"
BLUE, JADE, AMBER, LILAC, RED = "#215BAC", "#047767", "#BE731D", "#7651A0", "#BE4D36"


def table(file):
    with (OUT / file).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def frame(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, lw=.8, color=RULE)
    ax.tick_params(length=0, pad=6)


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if family in installed:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update({"font.size": 11.5, "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
                         "axes.edgecolor": RULE})
    fig = plt.figure(figsize=(13.4, 8.95), dpi=140)
    fig.text(.055,.938,"流匹配能否从中间点多发现一些异常？",size=22,weight="bold")
    fig.text(.055,.892,"MSTAR  /  ResNet18     同一张图在末个残差块前后的特征决定了直线路径。图中每个点是这一组样本预测误差的中位数。",
             size=12,color=TEXT)
    data = table("paths.csv")
    for i, (title, series, ticks) in enumerate([
        ("直接攻击的变化", [("pgd_8_255","PGD  8/255",BLUE,"o"), ("pgd_4_255","PGD  4/255",JADE,"s")],
         [0, 15, 30, 45, 60]), ("放大纵轴看 CW 和 DeepFool",
         [("cw","CW",RED,"o"), ("deepfool","DeepFool",LILAC,"^")], [0,2,4,6,8])]):
        ax = fig.add_axes([.078 + .48*i,.572,.393,.236])
        ax.set_title(title,loc="left",pad=13,fontsize=14,weight="bold")
        for k,label,c,mark in [*series, ("normal","正常图",INK,"D")]:
            med = [float(v["mse"])*1000 for v in data if v["group"] == k]
            ax.plot(np.arange(5),med,color=c,lw=2.2,ms=5.4,marker=mark,ls="--" if mark=="^" else "-",label=label)
        ax.set_xticks(range(5), ["起点","25%","50%","75%","终点"])
        ax.set_xlim(-.08,4.08)
        ax.set_yticks(ticks)
        ax.set_ylim(0,ticks[-1]*1.2)
        ax.set_ylabel("速度均方误差  × 1,000")
        frame(ax)
        ax.legend(ncol=3,loc="upper right",bbox_to_anchor=(1.025,1.038),fontsize=10.2,
                  columnspacing=1.05,handletextpad=.45,frameon=False)
    fig.text(.055,.472,"八项直接攻击的 TPR@5%",size=14,weight="bold")
    by_method = {r["method"]:100*float(r["tpr5"]) for r in table("summary.csv") if r["conditions"]=="eight"}
    ax = fig.add_axes([.178,.143,.281,.28])
    for i,(m,label) in enumerate([("regression","普通神经网络回归"), ("endpoint_avg","流匹配只看两端"),
                                  ("flow","流匹配看五点"), ("internal","只看三个中间点"),
                                  ("cosine","五点只看方向")]):
        val = by_method[m]
        ax.barh(i,val,height=.53,color=JADE if m=="flow" else "#89A6BE")
        ax.text(-3,i,label,ha="right",va="center",fontsize=11.5)
        ax.text(val+1.5,i,f"{val:.2f}%",va="center",fontsize=11,weight="bold" if m=="flow" else "normal")
    frame(ax,"x")
    ax.set_xlim(0,103)
    ax.set_xticks([0,25,50,75,100])
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    fig.text(.537,.472,"用 17° 定阈值，15° 有多少正常图会报警？",size=14,weight="bold")
    ax = fig.add_axes([.6,.143,.35,.28])
    with np.load(OUT / "source.npz",allow_pickle=False) as f:
        cal=f["cal17_values"][:,0]
    cut = np.sort(cal)[389]
    series = [(cal, "17° 校准", BLUE)]
    for name,title,col in (("normal","15° 常规",JADE),("external","15° 未见车",RED)):
        with np.load(OUT / "scores" / (name + ".npz"), allow_pickle=False) as f:
            series.append((f["values"][:,0],title,col))
    for arr,title,col in series:
        x=np.r_[0.,np.sort(arr)*1000,9.]
        y=100*(1.-np.r_[0,np.arange(1,len(arr)+1),len(arr)]/len(arr))
        v=100*np.mean(arr>cut)
        ax.step(x,y,lw=2.0,where="post",color=col)
        ax.scatter([cut*1000],[v],color=col,s=29,zorder=3)
        ax.text(cut*1000+.29,v+1.2,f"{title}   {v:.2f}%",color=col,va="bottom",fontsize=10.5,
                bbox=dict(facecolor="white",alpha=.92,pad=.4,edgecolor="none"))
    ax.axvline(cut*1000,ls="--",lw=1.4,c=TEXT,zorder=1)
    ax.set_xlim(.5,8.5)
    ax.set_ylim(-2,104)
    ax.set_xticks([1,2,3,4,5,6,7,8])
    ax.set_yticks([0,25,50,75,100])
    ax.set_xlabel("报警阈值  × 1,000",labelpad=4)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    frame(ax)
    fig.text(.055,.041,"左下按测试 ROC 比较，每种方法在 818 张常规正常图上都误报 40 张。右下虚线为 409 张 17° 正常图校准得到的固定阈值。",
             color=TEXT,fontsize=11.4)
    fig.savefig(OUT / "流匹配路径与检测对照.png",facecolor="white")
    plt.close(fig)
    direction_plot()


def direction_plot():
    import json
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    fields = lock["methods"]
    with np.load(OUT/"scores"/"normal.npz", allow_pickle=False) as f:
        normal, category = f["values"], f["label"]
    with np.load(OUT/"scores"/"autoattack_4_255.npz", allow_pickle=False) as f:
        attack = f["values"]
    subsets = [(normal[category!=0], "其他九类正常图", "#8295A8", .38),
               (normal[category==0], "2S1 正常图", RED, .82),
               (attack, "AutoAttack  4/255", BLUE, .42)]
    fig = plt.figure(figsize=(13.4, 6.55), dpi=140)
    fig.text(.055, .92, "只看方向时，哪些正常图抬高了报警线？", size=21, weight="bold")
    fig.text(.055, .855, "每个点代表一张图。两个分数分别按 818 张正常图中误报 40 张划线，虚线上方为报警样本。",
             size=12.5, color=TEXT)
    for i,(name,title) in enumerate([("cosine", "只看方向偏差"), ("flow", "计算完整速度误差")]):
        j = fields.index(name)
        threshold = np.sort(normal[:,j])[-41]
        accepted = int(sum(attack[:,j] > threshold))
        n2 = int(sum((normal[:,j] > threshold) & (category==0)))
        ax = fig.add_axes([.083+.481*i, .245, .39, .454])
        for points,label,color,alpha in subsets:
            speed = np.sqrt(points[:,fields.index("displacement")])
            ax.scatter(speed, points[:, j]*1000, s=12, c=color, edgecolors="none",alpha=alpha, label=label)
        ax.axhline(1000*threshold,lw=1.45,ls="--",color=INK)
        ax.set_title(title,fontsize=14,loc="left",weight="bold",pad=13)
        ax.text(1.,1.06,f"检出 {accepted} / {len(attack)}", color=BLUE, size=12.5, weight="bold",
                transform=ax.transAxes,ha="right")
        ax.set_xlabel("实际特征变化量（各通道的均方根）",labelpad=6)
        ax.set_ylabel("分数  × 1,000")
        ax.set_yscale("log")
        ticks = [1, 2, 5, 10, 20, 50]
        ax.set_yticks(ticks, [str(z) for z in ticks])
        ax.set_xlim(0, 1.04*max(np.sqrt(a[:,fields.index("displacement")]).max() for a, *_ in subsets))
        frame(ax)
        fig.text(.083+.481*i,.107,f"40 张误报中，{n2} 张来自 2S1。",color=INK,fontsize=12,weight="bold")
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, bbox_to_anchor=(.5,.004), loc="lower center",
                       ncol=3, frameon=False, markerscale=2.3, handletextpad=.1)
    fig.savefig(OUT / "方向与整体误差.png",facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
