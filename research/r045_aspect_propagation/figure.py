"""Single-page comparison of the paired and single-input measurements."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from measure import OUT, P
from verify import table

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"], "axes.unicode_minus":False})
ink, faint, teal, red = "#122e45", "#526b80", "#007e77", "#c5522f"


def run():
    cond = table("conditions").query("test=='main'").copy()
    cond["kind"] = cond.attack.str.replace(r"^.*_(\d+)_255$", r"\1/255", regex=True)
    base = cond.groupby("kind").base.sum()
    stats = table("by_kind").set_index("kind").join(base)
    df = pd.concat([table("single"), table("retrieval")])
    x = df.pivot_table(index="method", columns="group", values="rate")
    x["eight"] = x[P["conditions"]].mean(axis=1)
    x["six"] = x[P["conditions"][:6]].mean(axis=1)
    x.to_csv(OUT/"summary.csv", encoding="utf-8")
    fig = plt.figure(figsize=(13.4, 8.3), facecolor="#f6f9fa")
    def label(x, y, s, size=12, color=ink, **kwargs):
        fig.text(x, y, s, fontsize=size, color=color, va="center", **kwargs)
    label(.055, .935, "浅层变化相近时，受扰样本在深层偏得更远", 23, weight="bold")
    label(.055, .882, "MSTAR 线性幅度版   /   15° 俯角   /   4 个分类器   /   8 种已有攻击条件", 12, faint)
    label(.055, .800, "01   有干净原图时，比较两种变化", 15, weight="bold")
    label(.055, .752, "受扰距离 ÷ 同车近方位距离，逐对取比后取中位数", 11, faint)
    ax = fig.add_axes([.085,.33,.39,.37],facecolor="none")
    ax.set_xticks(range(3), ["浅层","中层","深层"])
    ax.set_ylim(0,5.25)
    ax.set_yticks([1,2,3,4,5])
    ax.grid(axis="y",color="#dce6e9")
    ax.axhline(1,color=faint,ls="--",lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=11,colors=faint,pad=8)
    ax.set_xlim(-.1,2.65)
    for k,col,dy in zip(["8/255","4/255","deepfool","cw"],[teal,ink,"#9a76b8",red],[.08,-.1,.02,-.04]):
        r = stats.loc[k]
        v = r[["early","middle","late"]].values
        ax.plot(range(3),v,linewidth=2.6,color=col,marker="o",markersize=6)
        name = {"deepfool":"DeepFool","cw":"CW"}.get(k,k)
        ax.text(2.08,v[-1]+dy,f"{name}   {v[-1]:.2f}",color=col,va="center",fontsize=10)
    label(.055,.224,"浅层距离匹配覆盖率",12,weight="bold")
    for k,loc in zip(["4/255","8/255","cw","deepfool"],[.055,.17,.285,.386]):
        r = stats.loc[k]
        name = {"deepfool":"DeepFool","cw":"CW"}.get(k,k)
        label(loc,.177,f"{name}  {r.n/r.base:.1%}",10,red if r.n/r.base<.1 else ink)
    label(.525,.800,"02   只给待测图和方位，换用正常参考库",15,weight="bold")
    label(.525,.752,"按模型和条件等权计算，阈值在独立正常场景校准",11,faint)
    for loc, title in zip([.525,.795,.865,.939],["方法","八项检出","正常误报","新车误报"]):
        label(loc,.677,title,11,faint,ha="left" if loc == .525 else "right")
    names = {"original":"第三轮方位子空间","ratio":"按预测类找图，深浅比","late":"同一批图，只看深层",
             "angle_ratio":"按灰度布局找图，深浅比","angle_late":"同一批图，只看深层","angle_class":"用最近参考图复核类别"}
    for i,(k,desc) in enumerate(names.items()):
        y = .606 - .073*i
        label(.525,y,desc,11)
        for loc,key in zip([.795,.865,.939],["eight","normal","external"]):
            val = x.loc[k,key]
            label(loc,y,f"{val:.2%}",11,red if key=="external" else teal if key=="eight" else ink,ha="right")
    label(.055,.085,"左图只描述已配对样本，不衡量单图检出率。右图的新车来自 BMP2、T72 的 12 个未见车辆序列。",11,faint)
    fig.savefig(OUT/"跨层传播对照.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    run()
