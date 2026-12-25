"""Illustrate one image after evaluation. No selection by source label or pair identity."""
import numpy as np
from scipy.special import expit
from common051 import data, require, Q, OUT, TAGS, setup, select_images, save_table
from capture051 import load
from scores051 import read_scores
from order051 import predict, trained
from ablate051 import C, K
from split051 import evidence, strongest
from figure051 import plt, fonts, read, VOTE, INK, SUB, MD, NAMES


def example():
    t = C["example_tag"]
    a, rec = read_scores(t, K), load(t, K)
    ok = np.flatnonzero(a["success"])
    rank = (len(ok)-1)//2
    i = ok[np.argsort(a["corrected_max"][ok], kind="stable")[rank]]
    x, ix = select_images(t, data.clean("normal"))
    require(np.array_equal(rec["index"], ix), "order")
    logits, d = predict(trained(), x[i:i+1], rec["coords"])
    w = expit(-np.sign(d)*logits.astype(float))*(d != 0)
    matrix = evidence(rec["delta"][i:i+1], w, slice(None))
    f, g, maximum = strongest(matrix)
    np.testing.assert_allclose(maximum[0], a["corrected_max"][i], rtol=1e-6)
    z = rec["z"][i]
    order = np.argsort(-z, kind="stable")
    first = order[0]
    names = data.manifest()["class_names"]
    label, pred = names[a["label"][i]], names[first]
    rows = []
    for r, other in enumerate(order[1:], 2):
        margin = rec["delta"][i,:,first]-rec["delta"][i,:,other]
        less = int(np.sum(margin > Q["min_logit_diff"]))
        more = int(np.sum(margin < -Q["min_logit_diff"]))
        rows.append(dict(tag=t, id=a["ids"][i], scene=a["scene"][i], count=len(ok), position=rank+1,
                         pred=pred, label=label, rank=r, other=names[other], smaller=less, larger=more,
                         same=K-less-more, score=matrix[0,first,other],
                         overall_maximum=maximum[0], strongest=(first==f[0] and other==g[0])))
    return save_table("example_votes", rows)


def plot(rows):
    fonts()
    ref = rows.iloc[0]
    threshold = read("screen_1024_summary").set_index("method").loc["corrected_max","threshold"]
    fig = plt.figure(figsize=(12.6, 7.3), dpi=155)
    ax = fig.add_axes([.226,.18,.59,.57])
    fig.text(.055,.91, f"模型把 {ref.label} 误判为 {ref.pred}", weight="bold", size=21)
    fig.text(.055,.848, f"{NAMES[TAGS.index(ref.tag)]}　·　按检测分数从低到高排列，取 {ref['count']} 次成功误判中的第 {ref.position} 张。"
             f"每次交换一对相邻像素，观察 {ref.pred} 与其他类别的得分差。", color=SUB, size=10.5)
    ax.set(xlim=(0,K), ylim=(len(rows)-.5,-.5))
    ax.axis("off")
    fig.text(.054,.777,"排名",weight="bold", size=10)
    fig.text(.105,.777,"其余类别",weight="bold", size=10)
    fig.text(.866,.777,"校正得分",weight="bold", size=10)
    for left, color, desc in [(0,VOTE,"差距缩小"),(.32,"#D3DDE6","几乎不变"),(.62,"#687F97","差距扩大")]:
        ax.scatter(left+.012,1.063,s=58,marker="s",color=color,transform=ax.transAxes,clip_on=False)
        ax.text(left+.036,1.063,desc,va="center",size=10,color=INK,transform=ax.transAxes)
    for j, row in enumerate(rows.itertuples()):
        emph = row.other == row.label
        style = dict(va="center", size=11, weight="bold" if emph else "normal",
                     color=MD if emph else INK, transform=ax.get_yaxis_transform())
        ax.text(-.274,j,str(row.rank),ha="center",**style)
        ax.text(-.205,j,row.other+("  ·  真值" if emph else ""),ha="left",**style)
        ax.text(1.129,j,f"{row.score:.2f}",ha="right",**style)
        start = 0
        for value, color in [(row.smaller,VOTE),(row.same,"#D3DDE6"),(row.larger,"#687F97")]:
            ax.barh(j,value,height=.62,left=start,color=color)
            if value >= .1*K:
                ax.text(start+.5*value,j,str(value),ha="center",va="center",color="white",size=10)
            start += value
    fig.text(.055,.092, f"差距缩小，说明交换前的排列更支持 {ref.pred}。右列计算双方的加权票差，在正常图中较少见的排列占更大权重。",size=10,color=SUB)
    fig.text(.055,.049, f"图中只列与预测第一名有关的 9 对。检测时考察所有 45 对，本图最高分 {ref.overall_maximum:.2f}，报警阈值 {threshold:.2f}。",size=10,color=SUB)
    fig.savefig(OUT/"一张图的逐对投票.png")
    plt.close(fig)


if __name__ == "__main__":
    setup()
    result = example()
    print(result.round(4).to_string(index=False))
    plot(result)
