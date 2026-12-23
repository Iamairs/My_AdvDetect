"""Publication-scale charts, with example indices and unmodified sample intensities."""

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import yaml

from common import ROOT, DATA, HERE, OUT, P, CFG, MODELS, PLAN, OLD, read_json, require, sha

F = yaml.safe_load((HERE / "figures.yaml").read_text("utf8"))
DEST = OUT / "figures"
OLD_COLOR, NEW_COLOR, RED = F["colors"]
INK = "#172838"
NOTE = "#475A6B"
RULE = "#D8E0E6"
mpl.rcParams.update(
    {
        "font.family": F["font"],
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.edgecolor": RULE,
        "text.color": INK,
        "xtick.color": NOTE,
        "ytick.color": NOTE,
        "axes.labelcolor": NOTE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "savefig.facecolor": "white",
    }
)


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def save(fig, tag):
    for suffix, dpi in [(".png", F["dpi"]), (".pdf", F["dpi"]), ("_preview.png", F["preview_dpi"])]:
        fig.savefig(DEST / (tag + suffix), dpi=dpi, facecolor="white")
    plt.close(fig)


def pairplot(ax, labels, old, new, head, low=False):
    y = np.arange(len(labels))[::-1]
    ax.set_xlim(-2, 104)
    ax.set_ylim(-0.6, len(y) - 0.25)
    ax.set_yticks(y, labels)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.grid(axis="x", lw=0.7, color="#E0E7EB", zorder=-1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=10.5)
    ax.set_title(head, loc="left", fontsize=13, pad=36, fontweight="bold")
    ax.text(
        1.05,
        1.035,
        "原方位",
        ha="center",
        transform=ax.transAxes,
        color=OLD_COLOR,
        fontweight="bold",
        fontsize=10,
    )
    ax.text(
        1.235,
        1.035,
        "五视图",
        ha="center",
        transform=ax.transAxes,
        color=NEW_COLOR,
        fontweight="bold",
        fontsize=10,
    )
    for n, (a, b, j) in enumerate(zip(old, new, y)):
        if n % 2 == 0:
            ax.axhspan(j - 0.46, j + 0.46, color="#F5F8FA", zorder=-2)
        ax.plot([a, b], [j, j], lw=2.2, color="#A8B6C3", zorder=1)
        ax.scatter(
            [a], [j + 0.048], color=OLD_COLOR, s=52, marker="s", zorder=2, lw=0.5, edgecolor="white"
        )
        ax.scatter(
            [b], [j - 0.048], color=NEW_COLOR, s=64, marker="o", zorder=3, lw=0.6, edgecolor="white"
        )
        better = (b < a) if low else (b > a)
        ax.text(
            1.05,
            j,
            f"{a:.2f}",
            ha="center",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=OLD_COLOR,
            fontsize=10,
        )
        ax.text(
            1.235,
            j,
            f"{b:.2f}",
            ha="center",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=NEW_COLOR if better else RED,
            fontsize=10,
            fontweight="bold",
        )


def overview():
    main = table("self_by_attack").pivot(index="attack", columns="method", values="tpr")
    controls = table("self_controls_summary").pivot(
        index="condition", columns="method", values="alarm"
    )
    agg = table("self_summary").query("group=='primary'").set_index("method")
    attacks = P["primary"] + P["secondary"] + P["supplementary"]
    benign = ["external", "halfpixel", "gaussian4", "speckle", "brightness", "shift1"]
    fp = controls.loc[benign].copy()
    fp.loc["wrong"] = agg.fpr_wrong
    fp.loc["normal"] = agg.fpr
    fig = plt.figure(figsize=(14.6, 6.4))
    ax = fig.add_axes([0.136, 0.18, 0.282, 0.61])
    bx = fig.add_axes([0.62, 0.18, 0.282, 0.61])
    pairplot(
        ax,
        [
            "FGSM   4/255",
            "PGD   4/255",
            "AutoAttack   4/255",
            "FGSM   8/255",
            "PGD   8/255",
            "AutoAttack   8/255",
            "CW",
            "DeepFool",
        ],
        main.loc[attacks, "original"],
        main.loc[attacks, "self_consensus"],
        "（a）成功攻击检出率（%）   越高越好",
    )
    pairplot(
        bx,
        [
            "新车辆序列",
            "半像素重采样",
            "高斯噪声",
            "乘性噪声",
            "亮度提高 5%",
            "右移 1 像素",
            "正常错分图",
            "全部正常图",
        ],
        fp.original,
        fp.self_consensus,
        "（b）正常图误报率（%）   越低越好",
        True,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=OLD_COLOR, marker="s", linestyle="None", label="原方位子空间法"),
            Line2D([], [], color=NEW_COLOR, marker="o", linestyle="None", label="五视图法"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.003),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.049,
        0.036,
        "四个线性幅度模型等权平均，各自以独立正常图校准至 5% 目标误报。红色数字标出五视图表现变差的条件。",
        color=NOTE,
        fontsize=10,
    )
    save(fig, "01_检出与误报")


def evidence():
    q = table("exchange_summary")
    fig = plt.figure(figsize=(13.3, 5.8))
    ax = fig.add_axes([0.17, 0.21, 0.36, 0.63])
    bx = fig.add_axes([0.65, 0.21, 0.314, 0.63])
    grid = q.pivot(index="method", columns="group", values="tpr")
    methods = [
        "change_count",
        "probability_avg",
        "logit_avg",
        "logit_centered",
        "deep_avg",
        "deep_centered",
        "combined",
        "combined_vote",
    ]
    txt = [
        "只看改判次数",
        "概率逐张比较",
        "十类得分，逐张比较",
        "十类得分，先平均",
        "深层特征，逐张比较",
        "深层特征，先平均",
        "两种对称差合并",
        "合并并优先处理冲突",
    ]
    values = grid.loc[methods, ["primary", "secondary", "supplementary"]].to_numpy()
    cm = mpl.colors.LinearSegmentedColormap.from_list(
        "custom", ["#FBFCFD", "#D2E5E4", "#52A79C", "#006F62"]
    )
    ax.imshow(values, aspect="auto", vmin=25, vmax=101, cmap=cm)
    ax.set_xticks([0, 1, 2], ["4/255", "8/255", "CW、DeepFool"])
    ax.set_yticks(np.arange(len(txt)), txt)
    ax.tick_params(length=0, pad=8, labelsize=10.5)
    for i in range(len(txt)):
        for j in range(3):
            a = values[i, j]
            ax.text(
                j,
                i,
                f"{a:.2f}",
                ha="center",
                va="center",
                color="white" if a > 77 else INK,
                fontsize=11,
                fontweight="bold" if i in (5, 7) else "normal",
            )
    ax.set_xticks([0.5, 1.5], minor=True)
    ax.set_yticks(np.arange(0.5, len(txt) - 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.4)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "（a）同一组五张图，不同打分方式的检出率（%）",
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=17,
    )
    share = (
        table("share")
        .groupby(["group", "block"])
        .med_share.mean()
        .unstack()
        .loc[["normal", "primary", "secondary", "supplementary"]]
        * 100
    )
    x = np.arange(len(share))
    for off, col, label, color in [
        (-0.18, "deep", "深层特征", OLD_COLOR),
        (0.18, "logit", "十类得分", NEW_COLOR),
    ]:
        bars = bx.bar(x + off, share[col], width=0.32, color=color, label=label, zorder=3)
        bx.bar_label(bars, fmt="%.1f", fontsize=9.5, padding=3, color=color)
    bx.set_ylim(0, 113)
    bx.set_yticks([0, 25, 50, 75, 100])
    bx.set_xticks(x, ["正常图", "4/255", "8/255", "CW 与\nDeepFool"])
    bx.set_axisbelow(True)
    bx.grid(axis="y", color=RULE, lw=0.7)
    bx.tick_params(length=0, pad=5, labelsize=10)
    bx.spines["left"].set_visible(False)
    bx.legend(ncol=2, loc="upper center", frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.028))
    bx.set_title(
        "（b）中心偏差占总平方差的比例（%）", loc="left", fontsize=12, fontweight="bold", pad=17
    )
    fig.text(
        0.035,
        0.071,
        "总平方差 = 中心对四邻均值的平方差 + 四邻内部方差。右图先在每个模型、每个条件内求样本占比的中位数，再做等权平均。",
        color=NOTE,
        fontsize=9.5,
    )
    fig.text(
        0.035,
        0.027,
        "4/255 和 8/255 各含 FGSM、PGD、AutoAttack。各规则使用相同正常折独立校准。改判次数只有五档，因此实际误报低于 5%。",
        color=NOTE,
        fontsize=9.5,
    )
    save(fig, "02_对称平均的作用")


def example(cfg):
    name = cfg["model"]
    tag = cfg["condition"]
    df = pd.read_csv(OUT / f"{name}_paired.csv.gz")
    frame = df[df.condition == tag]
    if cfg["state"] == "gained":
        frame = frame[frame.success & ~frame.orig & frame.alarm]
    if cfg["state"] == "lost":
        frame = frame[frame.success & frame.orig & ~frame.alarm]
    if cfg["state"] == "vote_error":
        frame = frame[
            (~frame.ok) & frame.alarm & frame.conflict & (frame.deep <= 1) & (frame.output <= 1)
        ]
    # Deterministic representative near the joint rank median. No manual example swapping.
    rank_distance = (
        frame[["reference_ratio", "deep", "output"]].rank(pct=True).sub(0.5).abs().sum(axis=1)
    )
    row = frame.loc[rank_distance.idxmin()]
    k = int(row.id)
    with np.load(OLD / f"{name}_features.npz") as stored:
        chip = stored["paths"][k]
    manifest = read_json(DATA / "conversion_manifest.json")
    require(
        sha(DATA / chip)
        == next(r["png_sha256"] for r in manifest["records"] if r["output"] == chip),
        chip,
    )
    with Image.open(DATA / chip) as im:
        raw = np.asarray(im.convert("L")).astype(float) / 255
    if tag == "normal":
        image = raw
    else:
        m = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
        spec = m["models"][name]
        cfgpath = read_json(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
        source = next(
            r
            for p in cfgpath["archives"]
            if (r := ROOT / p / name / tag / "adv_images.npy").exists()
        )
        require(
            sha(source)
            == read_json(ROOT / m["output_dir"] / f"{name}_binding.json")["cache_sha256"][tag],
            source,
        )
        image = np.load(source, mmap_mode="r")[k, 0].copy()
    labels = manifest["class_names"]
    with np.load(OUT / f"{name}_views.npz") as views:
        predictions = views["views"][PLAN["models"][name]["n_cal"] + row.name].argmax(1)
    audit = dict(
        model=name,
        condition=tag,
        example=k,
        subgroup=len(frame),
        file=chip,
        scene=row.scene,
        truth=labels[int(row.true)],
        pred=labels[int(row.pred)],
        neighbors=" / ".join(labels[i] for i in predictions),
        original=row.reference_ratio,
        deep=row.deep,
        output=row.output,
        conflict=row.conflict,
        baseline=row.orig,
        five=row.alarm,
    )
    return raw, image, audit


def cases():
    examples = [example(cfg) for cfg in F["cases"]]
    pd.DataFrame([a[2] for a in examples]).to_csv(
        DEST / "案例索引.csv", index=False, encoding="utf8"
    )
    fig = plt.figure(figsize=(13.7, 7.3))
    for x, t in [
        (0.04, "判定变化"),
        (0.226, "原图"),
        (0.356, "检测输入"),
        (0.55, "各项相对报警线的倍数"),
        (0.764, "五个位置的分类结果"),
    ]:
        fig.text(
            x,
            0.942,
            t,
            fontsize=12,
            fontweight="bold",
            ha="left" if x in [0.04, 0.764] else "center",
        )
    for i, (cfg, (raw, image, d)) in enumerate(zip(F["cases"], examples)):
        top = 0.905 - i * 0.263
        mid = top - 0.116
        fig.add_artist(
            Line2D([0.034, 0.963], [top, top], transform=fig.transFigure, lw=0.9, color=RULE)
        )
        fig.text(
            0.041,
            mid + 0.051,
            cfg["label"],
            fontsize=14,
            fontweight="bold",
            color=NEW_COLOR if i == 0 else RED,
        )
        fig.text(0.041, mid - 0.004, cfg["model_text"] + "   #" + str(d["example"]), fontsize=10.5)
        fig.text(0.041, mid - 0.052, cfg["condition_text"], fontsize=10.4, color=NOTE)
        for cx, pix in [(0.226, raw), (0.356, image)]:
            ax = fig.add_axes([cx - 0.056, mid - 0.108, 0.112, 0.212])
            ax.imshow(pix, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_axis_off()
        ax = fig.add_axes([0.477, mid - 0.083, 0.204, 0.155])
        ax.set_xscale("log")
        ax.set_xlim(0.21, 24)
        ax.set_ylim(-0.65, 2.65)
        ax.set_yticks([2, 1, 0], ["原方位", "深层", "输出"])
        ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
        ax.axvline(1, lw=1.2, color=INK, ls="--")
        ax.tick_params(length=0, pad=4, labelsize=9.3)
        ax.spines["left"].set_visible(False)
        for y, k in [(2, "original"), (1, "deep"), (0, "output")]:
            val = d[k]
            color = OLD_COLOR if k == "original" else NEW_COLOR
            ax.plot([1, val], [y, y], color=color, lw=3.4, solid_capstyle="butt")
            ax.scatter(val, y, s=38, color=color, zorder=3)
            ax.text(
                val * 1.16 if val >= 1 else val / 1.12,
                y,
                f"{val:.2f}",
                va="center",
                ha="left" if val >= 1 else "right",
                color=color,
                fontsize=10.2,
            )
        fig.text(
            0.714, mid + 0.063, f"真实类别  {d['truth']}     中心预测  {d['pred']}", fontsize=10.4
        )
        fig.text(0.714, mid + 0.014, "四邻预测  " + d["neighbors"], fontsize=9.9, color=NOTE)
        fig.text(
            0.714,
            mid - 0.036,
            [
                "四邻依然判错，连续特征暴露了异常。",
                "五个位置一起变，做差后低于报警线。",
                "两项均低于报警线，四邻改判触发误报。",
            ][i],
            color=INK,
            fontsize=10.1,
        )
        fig.text(
            0.714,
            mid - 0.085,
            "原方位法"
            + ("报警" if d["baseline"] else "放行")
            + "    ·    五视图"
            + ("报警" if d["five"] else "放行"),
            fontsize=10.2,
            color=NEW_COLOR if i == 0 else RED,
            fontweight="bold",
        )
    fig.add_artist(
        Line2D([0.034, 0.963], [0.117, 0.117], transform=fig.transFigure, lw=0.9, color=RULE)
    )
    fig.text(
        0.04,
        0.065,
        "虚线为各项报警线，横轴采用对数刻度。五视图任一连续项超过 1 或发生四邻全冲突时报警。原图只作事后对照。",
        fontsize=10,
        color=NOTE,
    )
    fig.text(
        0.04,
        0.026,
        "每组取三项分数的百分位最接近组内中位数的样本。切片使用相同灰度范围，第三行两张图相同。",
        fontsize=10,
        color=NOTE,
    )
    save(fig, "03_真实案例")


def moved():
    """Compare the same still-correct clean pairs and still-wrong cached pairs."""
    q = table("location_pairs")
    main = q[q.group == "primary"]
    plain = main[main.method == "plain"].groupby("model")
    scan = main[main.method == "scan"].groupby("model")
    den = plain.shared.sum().loc[MODELS]
    bars = [
        (plain.before.mean().loc[MODELS], OLD_COLOR, "原位置，五视图"),
        (plain.after.mean().loc[MODELS], RED, "右移后，五视图"),
        (scan.after.mean().loc[MODELS], NEW_COLOR, "右移后，十三视图"),
    ]
    fig = plt.figure(figsize=(14.3, 6.3))
    ax = fig.add_axes([0.142, 0.23, 0.398, 0.555])
    bx = fig.add_axes([0.649, 0.23, 0.315, 0.555])
    y = np.arange(len(den))[::-1]
    for dy, (values, color, label) in zip([0.235, 0, -0.235], bars):
        group = ax.barh(y + dy, values, height=0.191, color=color, label=label)
        ax.bar_label(group, fmt="%.1f", padding=4, fontsize=9.5, color=color)
    ax.set_yticks(y, [f"{name}\n{n:,} 次" for name, n in zip(F["label"], den)])
    ax.set_xlim(0, 112)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_ylim(-0.48, 3.48)
    ax.grid(axis="x", lw=0.7, color=RULE)
    ax.set_title(
        "（a）同一批错判图，平移前后检出率（%）",
        loc="left",
        pad=48,
        fontsize=12.3,
        fontweight="bold",
    )
    ax.legend(
        loc="lower left",
        ncol=3,
        bbox_to_anchor=(-0.02, 1.01),
        fontsize=9.25,
        frameon=False,
        handlelength=1.25,
        columnspacing=1.45,
    )
    pairs = table("location_pairs_summary").query("method=='scan'").set_index("group")
    x = np.arange(2)
    for k, dx, color, name in [
        ("clean_peak_pair", -0.175, OLD_COLOR, "对应正常图"),
        ("peak_pair", 0.175, NEW_COLOR, "扰动图"),
    ]:
        vals = pairs.loc[["primary", "supplementary"], k]
        group = bx.bar(x + dx, vals, width=0.29, color=color, label=name)
        bx.bar_label(group, fmt="%.2f", padding=4, fontsize=10, color=color)
    bx.set_ylim(0, 112)
    bx.set_yticks(np.arange(0, 101, 20))
    bx.set_xticks(x, ["三种攻击 4/255", "CW 与 DeepFool"])
    bx.set_xlim(-0.56, 1.56)
    bx.grid(axis="y", color=RULE, lw=0.7)
    bx.set_title(
        "（b）两次最大响应都出现在原对齐位置的比例（%）",
        loc="left",
        pad=48,
        fontsize=12.1,
        fontweight="bold",
    )
    bx.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.01), frameon=False, fontsize=9.7)
    for a in [ax, bx]:
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=7, labelsize=10)
        a.spines["left"].set_visible(False)
    fig.text(
        0.033,
        0.105,
        "仅统计平移前后正常图都判对、扰动图都判错的配对。左图为 FGSM、PGD 和 AutoAttack 在 4/255 下的结果，共 19,434 次判定。",
        fontsize=10,
        color=NOTE,
    )
    fig.text(
        0.033,
        0.058,
        "右图检查同一幅图两次的响应峰值。平移前看峰值是否在中心，右移一像素后看峰值是否在向左移回的位置。两项同时满足才计入。",
        fontsize=10,
        color=NOTE,
    )
    fig.text(
        0.033,
        0.013,
        "每个模型、每个条件等权平均。五视图与十三视图沿用平移前的报警线，平移后正常误报分别为 4.57% 和 5.44%。",
        fontsize=9.5,
        color=NOTE,
    )
    save(fig, "04_位置依赖")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    overview()
    evidence()
    cases()
    moved()
    print(DEST)
