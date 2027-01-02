"""One figure, all three sources and the full fixed sequence of 16 steps."""
import csv
import hashlib
import json
from pathlib import Path
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = HERE.parents[1]/P["output"]
C = "#142F46"
MUTED = "#556C7C"
DIV = "#D8E2E9"
BLUE = "#1662B0"
ORANGE = "#C85720"
TEAL = "#007C72"
SOURCES = P["sources"]
ROWS = [
    ("regression","同容量单次回归"),("flow","五点原版"),("end","原版只读终点"),
    ("channel_mse","按位置和通道校正"),("scaled_mse","按预测难度校正"),
    ("transport","位移类别条件流"),("local_raw","同图条件流"),("local_transport","同图条件流除以方差"),
    ("md_deep","单图末层马氏距离"),("within_md","同图末层马氏距离"),("flow_3","局部旋转三位置（上轮）")]
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"text.color":C,"axes.labelcolor":MUTED,
                     "xtick.color":MUTED,"ytick.color":MUTED,"font.size":11.5,"pdf.fonttype":42})


def metric(src,key,col="tpr5"):
    return float(table[src,key][col])*100


def rule(fig,x0,x1,y):
    fig.add_artist(Line2D([x0,x1],[y,y],color=DIV,lw=1,transform=fig.transFigure))


def compare(fig):
    ax = fig.add_axes([.042,.182,.465,.594])
    ax.set(xlim=(-2.12,3.12),ylim=(len(ROWS),-1.05))
    ax.set_axis_off()
    pal = LinearSegmentedColormap.from_list("tpr",["#F5F8FA","#DCEFED","#97D3CB","#046E69"])
    for i,t in enumerate(["直接","VGG19 迁移","MobileNet 迁移"]):
        ax.text(i+.5,-.52,t,ha="center",va="center",color=MUTED,fontsize=10.8)
    ax.text(-2.10,-.52,"检测方法",ha="left",va="center",color=MUTED,fontsize=10.8)
    for i,(key,label) in enumerate(ROWS):
        strong = key in {"flow","channel_mse"}
        ax.text(-2.10,i+.5,label,va="center",color=C,fontsize=11.5,
                fontweight="bold" if strong else "normal")
        for j,src in enumerate(SOURCES):
            v = metric(src,key)
            ax.add_patch(Rectangle((j+.016,i+.041),.968,.918,facecolor=pal(v/62),edgecolor="none"))
            ax.text(j+.5,i+.5,f"{v:.2f}",ha="center",va="center",fontsize=12,
                    color="white" if v>=54 else C,fontweight="bold" if strong else "normal")


def steps(fig):
    ax = fig.add_axes([.58,.295,.325,.395])
    ax.set(xlim=(.65,16.35),ylim=(32,52),xticks=[1,4,8,12,16],yticks=[32,36,40,44,48,52])
    ax.grid(axis="y",lw=.8,color=DIV)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7,labelsize=11)
    ax.set_axisbelow(True)
    for prefix,title,color,marker,off in [
            ("flow","正向积分",BLUE,"o",0),
            ("back","反向积分",ORANGE,"s",-6),
            ("chord","已知两端，沿直线取点",TEAL,"^",6)]:
        values = [metric(SOURCES[0],prefix+"_%02d"%n) for n in range(1,17)]
        ax.plot(range(1,17),values,lw=2,marker=marker,color=color,markersize=5.3,
                markeredgecolor="white",markeredgewidth=.7,label=title)
        ax.annotate("%.2f"%values[-1],(16,values[-1]),xytext=(11,off),
                    textcoords="offset points",va="center",fontsize=11.6,color=color,fontweight="bold")
    ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(-.075,1.035),ncol=3,
              fontsize=10.8,columnspacing=1.1,handlelength=1.7,handletextpad=.4,borderaxespad=0)
    ax.set_xlabel("速度网络调用次数",labelpad=8,fontsize=11)
    fig.text(.548,.193,"正向只从起点出发，反向只从终点出发。直线对照用两端构造中间点。",
             fontsize=10.6,color=MUTED)


def main():
    global table
    sha = json.loads((OUT/"report.json").read_text(encoding="utf-8"))["tables"]["summary"]
    f = OUT/"summary.csv"
    if sha!=hashlib.sha256(f.read_bytes()).hexdigest():
        raise ValueError("summary")
    with f.open(encoding="utf-8-sig",newline="") as fp:
        table = {(q["source"],q["method"]):q for q in csv.DictReader(fp)}
    fig = plt.figure(figsize=(16,8.6),facecolor="white")
    fig.text(.042,.919,"CIFAR-10 上的层间流匹配与改进",fontsize=23,fontweight="bold")
    fig.text(.042,.866,"接收分类器为 ResNet18。各项显示正常误报率为 5% 时的检出率，单位为 %。",fontsize=12,color=MUTED)
    rule(fig,.042,.958,.837)
    fig.text(.042,.793,"同一检测器面对三种样本来源",fontsize=15,fontweight="bold")
    fig.text(.548,.793,"直接攻击下，积分 16 步能比第一步多检出吗？",fontsize=15,fontweight="bold")
    compare(fig)
    steps(fig)
    rule(fig,.042,.958,.142)
    fig.text(.042,.093,"每项误报 100 / 2,000 张正常图。FGSM、PGD、AutoAttack 的扰动上限均为 8/255，三项等权。",fontsize=11.5,color=MUTED)
    fig.text(.042,.05,"直接攻击共 4,466 张次，来自 VGG19 和 MobileNetV3-Large 的迁移攻击分别为 1,320 和 854 张次。",fontsize=11.5,color=MUTED)
    for ext in ("png","svg"):
        fig.savefig(OUT/("层间流匹配与动态过程."+ext),dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
