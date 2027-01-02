"""Draw same-ID comparisons and export a compact bilingual-readable report."""
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))["output"]
LABELS = {"within_md": "原条件重采样", "union_both": "加入自监督分数",
          "change_layer1": "第一阶段响应", "residual": "扣除可预测的响应",
          "joint_residual": "校正响应与末层联合"}
DATA = {"cifar10": "CIFAR-10", "mstar": "MSTAR", "cifar100": "CIFAR-100"}


def paired():
    rows = pd.read_csv(OUT/"same_ids.csv", encoding="utf-8-sig")
    groups = rows[rows.source == "resnet18"].groupby(["dataset", "method", "negative"])
    t = groups.auroc.mean().unstack()*100
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.85), sharey=True)
    for ax, ds in zip(axes, ("cifar10", "mstar")):
        mat = t.loc[ds].loc[list(LABELS)]
        labels = ["原始正常图", "高斯噪声", "均匀噪声", "JPEG" if ds == "cifar10" else "额外散斑"]
        mat = mat[["normal", "control__gaussian4", "control__noise_8",
                   "control__jpeg" if ds == "cifar10" else "control__speckle"]].to_numpy()
        ax.imshow(mat, cmap="Blues", vmin=50, vmax=100, aspect="auto")
        ax.set_xticks(range(4), labels, fontsize=11)
        ax.set_yticks(range(len(LABELS)), LABELS.values(), fontsize=11)
        ax.tick_params(length=0, pad=9)
        ax.set_title(DATA[ds], fontsize=14, pad=12)
        for (y, x), val in np.ndenumerate(mat):
            ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if val > 83 else "#13283d")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("只改变正常图的成像条件，检测 AUROC 会变多少？", fontsize=17, y=.97)
    fig.subplots_adjust(top=.79, left=.17, bottom=.20, right=.98, wspace=.07)
    fig.text(.17, .035, "每项只用同一批底图做比较。受扰图不变，列标题表示用作对照的正常图。"
             "数值为各项 AUROC 的等权平均（%）。", fontsize=10, color="#405169")
    fig.savefig(OUT/"同底图对照.png", dpi=155)
    plt.close(fig)


def summary():
    s = pd.read_csv(OUT/"summary.csv", encoding="utf-8-sig")
    c = pd.read_csv(OUT/"controls.csv", encoding="utf-8-sig")
    take = (s.panel == "all") & (s.method.isin(LABELS))
    s = s[take].copy()
    n = c.pivot(index=["dataset", "method"], columns="sample", values="fpr")
    s = s.merge(n.reset_index(), on=["dataset", "method"], validate="many_to_one")
    s["dataset"] = s.dataset.map(DATA)
    s["method"] = s.method.map(LABELS)
    names = dict(dataset="数据集", source="来源分类器", method="读数", count="攻击项数", n="成功张次",
                 auroc="AUROC", tpr5="TPR@5%", fixed_tpr="固定TPR", fixed_fpr="固定FPR",
                 gaussian4="高斯误报", noise_8="均匀误报", jpeg="JPEG误报", speckle="散斑误报",
                 external="未见车辆误报", brightness="亮度误报")
    s = s[list(names)]
    s.iloc[:, 5:] *= 100
    s.rename(columns=names).to_csv(OUT/"分来源汇总_百分数.csv", encoding="utf-8-sig",
                                  index=False, float_format="%.3f")


if __name__ == "__main__":
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    paired()
    summary()
