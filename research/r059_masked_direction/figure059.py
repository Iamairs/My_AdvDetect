"""One median case plus the entire diagnostic sample, without additional model runs."""
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))["output"]
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"plot_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from core059 import INFO, digest, read, check, write


def main():
    source = OUT/"small.npz"
    check(digest(source)==read(OUT/"verified.json")["small"],"unverified panel")
    with np.load(source,allow_pickle=False) as f:
        a = dict(f)
    detail=pd.read_csv(OUT/"precheck.csv",encoding="utf-8")
    cut=detail.query("method=='centered' and rule=='development'").cutoff.iloc[0]
    def valid(t):
        return (a["tag"]==t)&a["success"]
    pgd = valid("pgd_4_255")
    i = np.flatnonzero(pgd)[np.argsort(a["centered"][pgd])[pgd.sum()//2]]
    image_id = int(a["ids"][i])
    classes = INFO["classes"]
    u,v = np.triu_indices(len(classes),1)
    y,p = a["label"][i],a["pred"][i]
    ink, sub, aqua, ochre = "#142E43","#465D71","#007468","#B34C25"
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                         "axes.unicode_minus":False, "font.size":11, "text.color":ink,
                         "xtick.color":sub, "ytick.color":sub})
    fig=plt.figure(figsize=(13.7,8),facecolor="white")
    label = lambda x,y,s,size=11,color=ink,**kw:fig.text(x,y,s,fontsize=size,color=color,**kw)
    label(.046,.935,"哪些类别得到了分散在各处的细节支持？",21,weight="bold")
    label(.047,.885,f"按直接 PGD 检测分数取中位样本（图号 {image_id}）。每格代表一对车型，青色表示行相对列得到支持，橙色相反。",12,sub)
    cmap = LinearSegmentedColormap.from_list("pair",["#B94724","#F6F8F9","#00655D"])
    norm = TwoSlopeNorm(0,-24,24)
    tags = [("normal","普通图"),("gaussian4","加性噪声"),("cw","CW"),("pgd_4_255","直接 PGD")]
    for j,(k,title) in enumerate(tags):
        row = np.flatnonzero(valid(k)&(a["ids"]==image_id)).item()
        z = a["pair_centered"][row]
        mat = np.zeros((len(classes),len(classes)))
        mat[u,v],mat[v,u] = z,-z
        left=.047+j*.24
        ax=fig.add_axes([left,.505,.201,.302])
        ax.imshow(mat,norm=norm,cmap=cmap,aspect="auto")
        ax.set_xticks([y],[classes[y]],fontsize=10)
        if not j:
            ax.set_yticks([p],[classes[p]],fontsize=10)
        else:
            ax.set_yticks([])
        ax.tick_params(length=0)
        ax.set_title(title+"    "+f"{a['centered'][row]:.2f}",pad=9,fontsize=12,weight="bold",color=ink)
        ax.add_patch(Rectangle((y-.5,p-.5),1,1,linewidth=1.35,fill=False,edgecolor=ink))
        for spine in ax.spines.values():
            spine.set_visible(False)
    label(.046,.423,f"方框标出 {classes[p]} 相对 {classes[y]} 的位置。上方数字是全图 45 对车型中最大的绝对值。图中各组使用同一色阶。",10,sub)
    label(.046,.357,"同一报警线下，每一张图的位置",14,weight="bold")
    dot=fig.add_axes([.18,.103,.685,.205])
    keys = [("normal","普通图"),("wrong","自然错分"),("pgd_4_255","直接 PGD"),
            ("cw","CW"),("deepfool","DeepFool"),("transfer","VGG19 迁移 PGD")]
    rng = np.random.default_rng(59)
    for j,(t,name) in enumerate(keys):
        values = a["centered"][valid(t)]
        above = values>cut
        color = aqua if j>=2 else ochre
        dot.scatter(values,j+rng.uniform(-.17,.17,len(values)),s=27,alpha=.77,
                    c=np.where(above,color,"#AAB9C5"),linewidths=0)
        dot.text(1.035,j,f"{int(above.sum())} / {len(values)}",transform=dot.get_yaxis_transform(),
                 va="center",color=color,fontsize=11,weight="bold")
    dot.axvline(cut,color=ink,dashes=(3,3),lw=1.0)
    dot.text(cut,-.8,f"临时阈值 {cut:.2f}",va="bottom",ha="left",color=sub,fontsize=10)
    dot.set_xlim(0, max(32, np.ceil(a["centered"][pgd].max()+.5)))
    dot.set_ylim(len(keys)-.48,-.58)
    dot.set_yticks(np.arange(len(keys)),[name for _,name in keys])
    dot.set_axisbelow(True)
    dot.grid(axis="x",color="#EDF1F5")
    dot.tick_params(length=0,pad=8,labelsize=10)
    for sp in dot.spines.values():
        sp.set_visible(False)
    label(.887,.333,"报警数 / 总数",10,sub)
    label(.046,.023,"仅第 0 折前置检查。64 张普通图估计临时阈值，8 张自然错分另列。两组 PGD 的扰动上限均为 4/255，底图集合不同。",10,sub)
    file = OUT/"类别方向与迁移样本.png"
    fig.savefig(file,dpi=150)
    plt.close(fig)
    with Image.open(file) as image:
        image.thumbnail((1150,690))
        image.save(OUT/"preview.png")
    write(OUT/"figure.json",dict(sample=image_id,source=digest(source),png=digest(file)))
    print("figure",image_id)


if __name__=="__main__":
    main()
