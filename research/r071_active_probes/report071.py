"""Detection rates, false alarms, and signed paired differences at fixed and empirical cutoffs."""

import argparse

import numpy as np
import pandas as pd

from analyze071 import (
    MAIN,
    PEERS,
    REFS,
    ALL,
    EXTRA,
    PAIRS,
    DIRECT,
    CONTROLS,
    E,
    SEEDS,
    TRANSFER,
    OUT,
    HERE,
    REPORT,
    read,
    load,
    path,
    available,
    thresholds,
    check,
)

NAMES = {
    "proj": "保留行列和的条件重采样",
    "proj_uniform": "均匀重采样",
    "proj_raw": "采样距离",
    "proj_loss": "采样交叉熵",
    "swap": "区域同向性",
    "swap_all": "一次全交换",
    "swap_feature": "交换后特征比值",
    "swap_diff": "互补组差值",
    "cancel": "异区补偿",
    "cancel_a": "只处理 A 区",
    "cancel_after": "直接读补偿后误差",
    "cancel_unconditioned": "去掉反馈后的比值",
    "cancel_quiet_raw": "去掉反馈后的误差",
    "interact": "非线性作用",
    "interact_raw": "直接读非线性剩余",
    "interact_norm": "标准化剩余",
    "interact_single": "只读单区强度",
    "conflict": "结构与细节冲突",
    "conflict_fixed": "固定分解",
    "conflict_detail": "只减弱细节",
    "conflict_coarse": "只减弱局部结构",
    "invariant": "学习稳定干预",
    "invariant_random": "等能量随机方向",
    "invariant_shuffled": "学习方向错位",
    "invariant_relative": "学习与随机之比",
    "jpeg": "JPEG 深层变化",
    "jad": "JAD",
    "jpeg_limited": "对称限幅 JPEG",
    "jpeg_direction": "JPEG 分块变号对照",
    "md": "预测类特征马氏距离",
    "regression": "跨层回归",
    "gap": "前两名分差",
}
TAG = dict(zip(DIRECT, ["FGSM 4", "PGD 4", "AA 4", "FGSM 8", "PGD 8", "AA 8", "CW", "DeepFool"]))
TAG.update(
    normal="普通图",
    external="未见车辆",
    noise_8="均匀噪声",
    gaussian4="高斯噪声",
    speckle="乘性噪声",
    brightness="亮度增加",
    mistakes="自然错分",
    correct="原本分对",
    unseen_correct="未见车分对",
    unseen_wrong="未见车错分",
    direct8="直接八项",
    direct6="直接六项",
    vgg19="VGG19 来源",
    vit_tiny_patch16="ViT 来源",
    boundary="CW 和 DeepFool",
)
for source, tags in TRANSFER.items():
    for t, u in zip(tags, DIRECT[:6]):
        TAG[t] = TAG[source] + " " + TAG[u]


def pct(a, digits=2):
    if pd.isna(a):
        return "—"
    return f"{100*a:.{digits}f}%"


def signed(a):
    return f"{100*a:+.2f}"


def span(r):
    return f"[{signed(r.lo)}, {signed(r.hi)}]"


def tab(columns, rows):
    return "\n".join(
        [
            "| " + " | ".join(str(x) for x in row) + " |"
            for row in [columns, ["---"] + ["---:"] * (len(columns) - 1), *rows]
        ]
    )


def operating_rows(packs, rules):
    """One row per condition. FPR95 and the two ROC columns are descriptive only."""
    from analyze071 import auc, GROUPS, STORAGE, paired

    normal = packs["normal"]
    rest = len(normal["ids"])
    groups = [*DIRECT, *sum(TRANSFER.values(), []), *STORAGE]
    by_tag, overall = [], []
    for m in MAIN + REFS + PEERS + EXTRA:
        v = normal[m]
        limits = {k: c[m] for k, c in rules.items()}
        fpr = {k: float(np.mean(v > val)) for k, val in limits.items()}
        quantile1 = np.sort(v)[-int(E["secondary_fpr"] * rest) - 1]
        part = {}
        for tag in groups:
            if tag not in packs:
                continue
            p = packs[tag]
            score, n = p[m], len(p["ids"])
            hit = {k: int(np.count_nonzero(score > val)) for k, val in limits.items()}
            # Include the whole tied block at the first score reaching 95% recall.
            minimum = np.sort(score)[-((95 * n + 99) // 100)]
            fpr95 = np.mean(v >= minimum)
            part[tag] = dict(
                auc=auc(score, v),
                fixed=hit["fixed"] / n,
                strict=hit["strict"] / n,
                same_fp=hit["same_fp"] / n,
                same1=float(np.mean(score > quantile1)),
                source=hit["source"] / n,
                fpr95=fpr95,
            )
            source, _, label = tag.rpartition("__")
            start = v[paired(p, normal)] > limits["fixed"]
            alarms = score > limits["fixed"]
            extra = int((~start & alarms).sum())
            by_tag.append(
                {
                    "方法": NAMES[m],
                    "来源": {
                        "": "ResNet18",
                        "q8": "ResNet18 取整后",
                        "vgg19": "VGG19",
                        "vit_tiny_patch16": "ViT-Tiny",
                    }[source],
                    "攻击条件": TAG[label],
                    "成功误判数": n,
                    "父场景数": len(np.unique(p["scene"])),
                    "AUROC(%)": 100 * part[tag]["auc"],
                    "5%目标下检出数": hit["fixed"],
                    "5%目标下检出率(%)": 100 * part[tag]["fixed"],
                    "普通图误报数": round(fpr["fixed"] * rest),
                    "普通图总数": rest,
                    "5%目标下误报率(%)": 100 * fpr["fixed"],
                    "1%目标下检出数": hit["strict"],
                    "1%目标下检出率(%)": 100 * part[tag]["strict"],
                    "1%目标下误报率(%)": 100 * fpr["strict"],
                    "经验TPR@5%FPR(%)": 100 * part[tag]["same_fp"],
                    "经验TPR@1%FPR(%)": 100 * part[tag]["same1"],
                    "经验FPR@95%TPR(%)": 100 * fpr95,
                    "本组底图原有误报数": int(start.sum()),
                    "底图未报但受扰后报警数": extra,
                    "底图未报警组的检出率(%)": (
                        100 * extra / int((~start).sum()) if (~start).any() else np.nan
                    ),
                }
            )
        for tag, name in (
            ("direct8", "ResNet18 八项"),
            ("direct6", "ResNet18 六项"),
            ("vgg19", "VGG19 六项"),
            ("vit_tiny_patch16", "ViT-Tiny 六项"),
        ):
            keys = GROUPS[tag]
            if not set(keys) <= set(part):
                continue

            def percent(col):
                return 100 * float(np.mean([part[t][col] for t in keys]))

            overall.append(
                {
                    "方法": NAMES[m],
                    "来源与范围": name,
                    "成功误判次数": sum(len(packs[k]["ids"]) for k in keys),
                    "AUROC(%)": percent("auc"),
                    "5%目标下检出率(%)": percent("fixed"),
                    "5%目标下误报率(%)": 100 * fpr["fixed"],
                    "1%目标下检出率(%)": percent("strict"),
                    "1%目标下误报率(%)": 100 * fpr["strict"],
                    "经验TPR@5%FPR(%)": percent("same_fp"),
                    "经验TPR@1%FPR(%)": percent("same1"),
                    "经验FPR@95%TPR(%)": percent("fpr95"),
                    "17度校准检出率(%)": percent("source"),
                    "17度校准误报率(%)": 100 * fpr["source"],
                }
            )
    return by_tag, overall


def control_rows(packs, limits):
    normal = packs["normal"]
    for tag in CONTROLS:
        p = packs[tag]
        right = p["label"] == p["pred"]
        if tag != "external":
            for field in ("ids", "label", "scene"):
                check(np.array_equal(normal[field], p[field]), ("mismatched control", tag, field))
        subsets = [("全部", np.ones(len(right), bool)), ("分类正确", right), ("分类错误", ~right)]
        if tag == "external":
            subsets.extend((str(k), p["serial"] == k) for k in sorted(set(p["serial"])))
        else:
            subsets.append(("变化前后都分对", right & (normal["label"] == normal["pred"])))
        for sub, what in subsets:
            n = int(what.sum())
            if not n:
                continue
            for m in MAIN + REFS + PEERS + EXTRA:
                hit = p[m] > limits["fixed"][m]
                orig = normal[m] > limits["fixed"][m]
                k = int(hit[what].sum())
                row = {
                    "方法": NAMES[m],
                    "正常图类型": TAG[tag],
                    "子集": sub,
                    "图数": n,
                    "分错数": int((~right & what).sum()),
                    "误报数": k,
                    "实测误报率(%)": 100 * k / n,
                }
                if tag != "external":
                    row.update(
                        {
                            "原普通图误报数": int((orig & what).sum()),
                            "新增误报": int((~orig & hit & what).sum()),
                            "不再误报": int((orig & ~hit & what).sum()),
                        }
                    )
                yield row


def export(compact=False):
    first = SEEDS[0]
    packs = available(first, compact)
    if compact:
        packs = {k: p for k, p in packs.items() if k in ("normal", *DIRECT)}
    check(all(t in packs for t in DIRECT), "eight complete groups required")
    limits = thresholds(first, packs["normal"])
    rows, means = operating_rows(packs, limits)
    REPORT.mkdir(exist_ok=True, parents=True)
    if not compact:
        pd.DataFrame(control_rows(packs, limits)).to_csv(
            REPORT / "普通图误报.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
        )
    for name, data in [("逐项", rows), ("汇总", means)]:
        frame = pd.DataFrame(data)
        if compact and name == "汇总":
            frame = frame[frame["来源与范围"] == "ResNet18 八项"]
        filename = ("直接八项" if compact else "全部来源") + name + ".csv"
        frame.to_csv(REPORT / filename, index=False, encoding="utf-8-sig", float_format="%.4f")
        print(filename, len(frame))


def brief():
    """Read only completed groups; numerical results stay provisional until the audit."""
    first = SEEDS[0]
    if not path(first, "normal").with_suffix(".json").is_file():
        print("普通图尚未完成")
        return
    packs = available(first, True)
    normal = packs["normal"]
    limit = thresholds(first, normal)["fixed"]
    w = normal["pred"] != normal["label"]
    print("controls", len(w), w.sum())
    print("eligible", {k: len(p["ids"]) for k, p in packs.items()})
    table = []
    for m in MAIN + PEERS + REFS + ["jpeg_direction", "invariant_shuffled", "cancel_after"]:
        row = dict(name=m)
        for tag, p in packs.items():
            if tag.startswith("cal"):
                continue
            a = p[m] > limit[m]
            row[tag] = 100 * a.mean()
            if tag == "normal":
                row["FP"] = int(a.sum())
                row["mistakes"] = int(a[w].sum())
        for label, tags in [("mean", DIRECT), ("first6", DIRECT[:6]), *TRANSFER.items()]:
            if all(k in row for k in tags):
                row[label] = round(np.mean([row[k] for k in tags]), 2)
        table.append(row)
    print(pd.DataFrame(table).set_index("name").round(2).to_string())


class Tables:
    def __init__(self):
        def table(f):
            return pd.read_csv(REPORT / (f + ".csv"))

        first = SEEDS[0]
        self.items = table("detail").query("seed == @first").set_index(["rule", "method", "group"])
        self.summary = table("summary").query("seed == @first").set_index(["rule", "method"])
        self.ci = table("intervals").set_index(["rule", "method", "reference", "group"])
        self.shift = table("source_match")
        self.storage = table("storage")
        self.seed = table("stability").set_index(["method", "group"])
        self.diag = table("diagnostics").set_index("group")
        self.variation = table("cal_sensitivity").set_index(["rule", "method", "reference", "group"])
        self.count = lambda t: int(self.items.loc[("fixed", "gap", t), "n"])

    def quantity(self, m, tag, rule="fixed", counts=False):
        row = self.items.loc[(rule, m, tag)]
        return f"{int(row.k)}/{int(row.n)}" if counts else pct(row.rate)

    def attacks(self, names, tags, rule="fixed", counts=False, col="rate"):
        def show(m, t):
            if col == "rate":
                return self.quantity(m, t, rule, counts)
            return pct(self.items.loc[(rule, m, t), col])

        return tab(
            ["检测器"] + [TAG[t] if "__" not in t else TAG[t.split("__")[1]] for t in tags],
            [[NAMES[m]] + [show(m, t) for t in tags] for m in names],
        )

    def direct(self, names, rule="fixed"):
        rows = []
        for m in names:
            t = self.summary.loc[(rule, m)]
            rows.append(
                [
                    NAMES[m],
                    pct(t.direct8),
                    pct(t.auc_direct8),
                    pct(t.direct6),
                    pct(t.vgg19),
                    pct(t.vit_tiny_patch16),
                    pct(t.normal),
                    pct(t.external),
                ]
            )
        return tab(
            [
                "检测器",
                "八项检出",
                "八项 AUROC",
                "直接六项",
                "VGG19 六项",
                "ViT 六项",
                "普通误报",
                "未见车误报",
            ],
            rows,
        )

    def comparison(self, rule):
        rows = []
        for m in MAIN:
            b = PAIRS[m]
            d = self.ci.loc[(rule, m, b, "direct8")]
            rows.append(
                [
                    NAMES[m],
                    pct(self.summary.loc[(rule, m), "direct8"]),
                    NAMES[b],
                    pct(self.summary.loc[(rule, b), "direct8"]),
                    signed(d.value),
                    span(d),
                    self.quantity(m, "normal", rule, True),
                    self.quantity(b, "normal", rule, True),
                ]
            )
        return tab(
            ["检测器", "检出", "简化对照", "对照检出", "差值", "95% 区间", "方法误报", "对照误报"], rows
        )

    def controls(self, names):
        return self.attacks(
            names,
            [
                "normal",
                "mistakes",
                "external",
                "unseen_wrong",
                "noise_8",
                "gaussian4",
                "speckle",
                "brightness",
            ],
            counts=True,
        )

    def migration(self):
        fields = []
        for name in MAIN + REFS:
            v = self.summary.loc[("fixed", name)]
            row = [NAMES[name]]
            for g in ("direct6", *TRANSFER.keys()):
                row.extend([pct(v["auc_" + g]), pct(v[g])])
            fields.append(row)
        return tab(
            ["方法", "原来源 AUROC", "原来源检出", "VGG19 AUROC", "VGG19 检出", "ViT AUROC", "ViT 检出"],
            fields,
        )

    def source(self, name):
        vals = []
        for m in MAIN + REFS:
            subset = self.shift[(self.shift.source == name) & (self.shift.method == m)]
            vals.append(
                [
                    NAMES[m],
                    int(subset.n.sum()),
                    pct(subset.direct_rate.mean()),
                    pct(subset.transfer_rate.mean()),
                    int(subset.only_direct.sum()),
                    int(subset.only_transfer.sum()),
                ]
            )
        return tab(["检测器", "共同成功次数", "直接来源", "另一来源", "仅直接报警", "仅迁移报警"], vals)

    def quantized(self):
        return tab(
            ["条件与方法", "原成功数", "仍错数", "浮点全部检出", "同组浮点检出", "同组取整后检出"],
            [
                [
                    TAG[r.group] + " · " + NAMES[r.method],
                    r.n,
                    r.retained,
                    pct(r.raw_all),
                    pct(r.raw_retained),
                    pct(r.rounded),
                ]
                for r in self.storage.itertuples()
                if r.method in MAIN + REFS
            ],
        )

    def seeds(self):
        subsets = E["seeds_sensitivity"]

        def range_cell(key):
            r = self.seed.loc[key]
            return (
                f"{r.minimum*100:.1f}"
                if r.maximum == r.minimum
                else f"{r.minimum*100:.1f}–{r.maximum*100:.1f}"
            )

        return tab(
            ["检测器"] + [TAG[t] for t in subsets],
            [[NAMES[m]] + [range_cell((m, t)) for t in subsets] for m in MAIN],
        )

    def empirical(self):
        u = pd.read_csv(REPORT / "全部来源汇总.csv", encoding="utf-8-sig").set_index(
            ["方法", "来源与范围"]
        )
        rows = []
        for m in MAIN + REFS + ["proj_raw"]:
            h = u.loc[(NAMES[m], "ResNet18 八项")]
            rows.append(
                [
                    NAMES[m],
                    *[
                        pct(h[k] / 100)
                        for k in ["经验TPR@5%FPR(%)", "经验TPR@1%FPR(%)", "经验FPR@95%TPR(%)"]
                    ],
                ]
            )
        return tab(["方法", "TPR@5% FPR", "TPR@1% FPR", "FPR@95% TPR"], rows)

    def changed_alerts(self):
        df = pd.read_csv(REPORT / "全部来源逐项.csv", encoding="utf-8-sig")
        rows = []
        for m in ["proj", "md", "gap", "jpeg"]:
            for source in ("ResNet18", "VGG19", "ViT-Tiny"):
                q = df[
                    (df.方法 == NAMES[m])
                    & (df.来源 == source)
                    & df.攻击条件.isin([TAG[t] for t in DIRECT[:6]])
                ]
                check(len(q) == 6, source)
                rows.append(
                    [
                        NAMES[m],
                        source,
                        int(q.成功误判数.sum()),
                        int(q.本组底图原有误报数.sum()),
                        int(q["5%目标下检出数"].sum()),
                        int(q.底图未报但受扰后报警数.sum()),
                        pct(q["底图未报警组的检出率(%)"].mean() / 100),
                    ]
                )
        return tab(
            ["方法", "来源", "成功误判次数", "底图已报警", "受扰图报警", "新增报警", "原来未报时的检出"],
            rows,
        )

    def targeted(self):
        raw = pd.read_csv(REPORT / "普通图误报.csv", encoding="utf-8-sig").set_index(
            ["方法", "正常图类型", "子集"]
        )
        rows = []
        for tag in CONTROLS:
            entry = [TAG[tag]]
            for m in ("proj", "md", "proj_raw"):
                x = raw.loc[(NAMES[m], TAG[tag], "分类正确")]
                entry.append(f"{int(x['误报数'])}/{int(x['图数'])}（{pct(x['实测误报率(%)']/100)}）")
            rows.append(entry)
        return tab(["正常图类型", "条件重采样", "特征马氏距离", "采样距离"], rows)

    def validity(self):
        return tab(
            [
                "方法",
                "八项检出 5%",
                "八项检出 1%",
                "1% 实测误报",
                "17° 阈值误报",
                "17° 阈值检出",
                "同误报八项检出",
            ],
            [
                [
                    NAMES[m],
                    pct(self.summary.loc[("fixed", m), "direct8"]),
                    pct(self.summary.loc[("strict", m), "direct8"]),
                    pct(self.summary.loc[("strict", m), "normal"]),
                    pct(self.summary.loc[("source", m), "normal"]),
                    pct(self.summary.loc[("source", m), "direct8"]),
                    pct(self.summary.loc[("same_fp", m), "direct8"]),
                ]
                for m in MAIN + REFS
            ],
        )

    def calibration(self):
        cols = ["normal", "external", "noise_8", "direct8", "vgg19", "vit_tiny_patch16"]
        rows = []
        for method in ("proj", "md", "proj_raw"):
            for rule, text in (("fixed", "5%"), ("strict", "1%")):
                row = [NAMES[method] + " · " + text]
                for tag in cols:
                    q = self.variation.loc[(rule, method, "none", tag)]
                    row.append(f"{100*q.lo:.1f}–{100*q.hi:.1f}")
                rows.append(row)
        return tab(
            [
                "方法与误报目标",
                "普通误报",
                "未见车误报",
                "均匀噪声误报",
                "直接检出",
                "VGG19 检出",
                "ViT 检出",
            ],
            rows,
        )

    def mechanical(self):
        d = self.diag
        return tab(
            ["输入", "输入最离群", "补偿后剩余", "关反馈后剩余", "学习方向 / 随机", "学习方向 / 错位"],
            [
                [
                    TAG[k],
                    pct(d.loc[k, "rank8"]),
                    pct(d.loc[k, "cancelled"]),
                    pct(d.loc[k, "quiet"]),
                    pct(d.loc[k, "inv_ratio"]),
                    pct(d.loc[k, "inv_trained"] / d.loc[k, "inv_shuffled"]),
                ]
                for k in [*CONTROLS, *DIRECT, *[tags[1] for tags in TRANSFER.values()]]
            ],
        )


def export_stability():
    df = pd.read_csv(REPORT / "detail.csv")
    fixed = df[(df.rule == "fixed") & df.group.isin(E["seeds_sensitivity"])]
    rows = []
    for key in MAIN + ["md"]:
        for name in E["seeds_sensitivity"]:
            select = fixed[(fixed.method == key) & (fixed.group == name)].set_index("seed")
            check(set(select.index) == set(SEEDS) and select.n.nunique() == 1, (key, name))
            control = name in CONTROLS
            r = {
                "方法": NAMES[key],
                "样本": TAG[name],
                "指标": "误报率" if control else "检出率",
                "样本数": int(select.n.iloc[0]),
            }
            for seed in SEEDS:
                q = select.loc[seed]
                r[f"{seed} 报警数"] = int(q.k)
                r[f"{seed} 比例(%)"] = 100 * q.k / q.n
                r[f"{seed} AUROC(%)"] = np.nan if control else 100 * q.auroc
            rows.append(r)
    pd.DataFrame(rows).to_csv(
        REPORT / "三次训练对照.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )


def recovery_summary():
    """Conditional rates have their own denominators; empty subsets stay empty."""
    f = pd.read_csv(REPORT / "recovery.csv").set_index(["group", "subset"])
    rows = []

    def count(tag, name):
        if (tag, name) not in f.index:
            return "—"
        q = f.loc[(tag, name)]
        return f"{int(q.k)}/{int(q.n)}（{pct(q.rate)}）"

    for tag in [*DIRECT, *[g[1] for g in TRANSFER.values()]]:
        q = f.loc[(tag, "all")]
        rows.append(
            [
                TAG[tag],
                int(q.n),
                count(tag, "none_correct"),
                count(tag, "unchanged"),
                count(tag, "some_correct"),
                int(q.avg_correct),
            ]
        )
    return tab(
        [
            "来源与条件",
            "成功误判数",
            "八次均未分对时的检出",
            "八次预测都未变时的检出",
            "至少一次分对时的检出",
            "八份平均得分判对数",
        ],
        rows,
    )


def attribution(t):
    rows = []
    for name in ("proj", "proj_raw", "proj_uniform", "proj_loss", "md", "jpeg"):
        h = t.summary.loc[("same_fp", name)]
        rows.append(
            [
                NAMES[name],
                pct(h.direct8),
                pct(h.boundary),
                pct(h.external),
                pct(h.noise_8),
                pct(h.vgg19),
                pct(h.vit_tiny_patch16),
            ]
        )
    return tab(
        ["方法", "直接八项", "CW 与 DeepFool", "未见车辆误报", "均匀噪声误报", "VGG19 来源", "ViT 来源"],
        rows,
    )


def compile_report():
    t = Tables()
    export_stability()
    names = MAIN + REFS + PEERS + ["jpeg_direction"]
    size = {k: t.count(k) for k in DIRECT}
    ck = read(OUT / "frozen.json")
    facts = [
        "# 六种主动干预的检测指标",
        "单张 MSTAR 线性幅度图，冻结 ResNet18。主结果用预定第一次训练。以下所有百分比均为本轮实测，采用已有历史样本。取舍和比较见[实验记录](实验记录.md)，实现及对照说明见[方法说明](README.md)。",
        f"检测器在 17° 的 512 张正常图上拟合。15° 的 324 张独立普通图定阈值，目标误报 5%。另有 {t.count('normal')} 张留出普通图，其中 {t.count('mistakes')} 张自然错分。未见车辆 {t.count('external')} 张。只在已有 15° 第 0 折中测试，留出部分共 93 个父场景。只有一个分类器参与训练或推理。",
        f"直接八项按条件等权，合计 {sum(size.values()):,} 次成功误判，各条件可能重复使用底图。计算 AUROC 时，普通对照组包含自然错分，50% 表示排序接近随机。六项指 FGSM、PGD、AutoAttack 各 4/255 和 8/255。八项再加 CW 和 DeepFool。另两种来源均需在源模型上已有成功记录，且迁移后仍让原本分类正确的 ResNet18 判错。",
        "[中文汇总 CSV](../../outputs/20261229_六种主动干预预检/results/全部来源汇总.csv) · [逐项检测 CSV](../../outputs/20261229_六种主动干预预检/results/全部来源逐项.csv) · [普通图误报 CSV](../../outputs/20261229_六种主动干预预检/results/普通图误报.csv) · [三次训练对照](../../outputs/20261229_六种主动干预预检/results/三次训练对照.csv)",
        "## 独立阈值下的检出和误报",
        t.direct(names),
        "## 固定阈值逐项检出数",
        "分子是报警次数，分母是符合条件的成功误判数。AA 代表 AutoAttack，4、8 代表 4/255、8/255。所有方法在同一条件下用相同的样本。未拼接分数。",
        t.attacks(names, DIRECT, counts=True),
        "## 固定阈值逐项检出率",
        t.attacks(names, DIRECT),
        "## 逐项 AUROC",
        t.attacks(names, DIRECT, col="auroc"),
        "## 普通图误报数",
        "自然错分属于普通图，未见车错分属于未见车辆，均已含在各自总数里。均匀噪声上限 8/255，高斯噪声标准差 4/255，乘性噪声相对标准差 10%，亮度乘 1.05。四种普通变化均为模拟对照，不等同于现场实测散斑。",
        t.controls(names),
        "以下只看分类器在该输入上分对的正常图。此表使用同一条独立报警线，去掉错分只为排查误报原因。",
        t.targeted(),
        "## 只把自然错分作为普通对照的 AUROC",
        f"这组负例只有 {t.count('mistakes')} 张，来自本次留出的普通图。对照数量少，不用它选权重或估计稳定排名。",
        t.attacks(MAIN + REFS, DIRECT, col="auc_mistake"),
        "## 相对简化对照的检出差",
        "独立阈值的差值按百分点报告。按父场景成组重抽 2,000 次，同一场景下不同图、不同受扰版本共用抽样权重。区间只反映留出场景的变化，阈值和网络固定。多次比较没有做显著性校正。",
        t.comparison("fixed"),
        "统一限制在本批普通图至多 23 次误报，读取经验 ROC 的工作点。各方法按同一误报上限读取。以下是事后诊断，区间也固定该点，不代替独立校准结果。",
        t.comparison("same_fp"),
        "## 校准和误报要求改变之后",
        "5% 和 1% 两列分别用独立 15° 普通图校准。17° 一组用另外 409 张源域普通图按 5% 校准，直接到 15° 评价。最后一列用评价普通图，只用于比较。",
        t.validity(),
        "下表从评价集的经验 ROC 读取，达到 95% 检出时的误报由每种攻击各自取点后平均。它不能视作固定一个阈值后八项同时达到 95% 检出。前两列在 472 张普通图中分别允许 23 和 4 次误报。并列分数整体处理，不作插值。",
        t.empirical(),
        "单独考察校准样本对结果的影响。固定所有评价图，按 64 个校准场景成组有放回抽样 2,000 次，每次只用正常校准图重算分位点。下表是各项比例的第 2.5 至 97.5 百分位，单位为 %。正式结果仍沿用原阈值。1% 误报目标只由分数最高的几张图决定，抽中同一极端场景多次时阈值可能剧变。",
        t.calibration(),
        "## 来源改变之后",
        "下面三组只比较六项共有条件，普通图、负责分类的 ResNet18 和阈值不变。成功误判的样本数随来源变化，后文另列同底图交集。",
        t.migration(),
    ]
    for name, tags in TRANSFER.items():
        facts.extend(
            [
                f"**{TAG[name]}，冻结 ResNet18 负责最后判断。**",
                t.attacks(names, tags, counts=True),
                "固定阈值检出率",
                t.attacks(MAIN + REFS, tags),
                "逐项 AUROC",
                t.attacks(MAIN + REFS, tags, col="auroc"),
                "只保留两种来源都使同一张底图误判的交集。每组先算检出率，再对六项取平均。仅直接和仅迁移分别统计只报一侧的次数。",
                t.source(name),
            ]
        )
    facts.extend(
        [
            "## 只看原底图没有被误报的情况",
            "按六项的每个条件分别排除原来已报警的底图，最后一列对六组检出率取平均。计数可以重复包含同一底图。各方法排除的底图不尽相同，不能用这张表为不同方法排名。",
            t.changed_alerts(),
            "## 重采样是否需要把类别纠正回来",
            "第一种方法的事后分组。按完全相同的位置和随机数重放，报警沿用原分数与阈值。迁移样本只查看两个来源的 PGD 4/255。八次预测都未变的样本是八次都未分对的子集。最后一列先平均八组分类得分再判断类别，和检测判决无关。破折号表示没有对应样本。",
            recovery_summary(),
            "## 保持普通图误报数一致时，重采样的哪些环节有用",
            "这里将阈值放在 472 张留出普通图上统一误报 23 张的位置，事后检查分母、均匀采样和直接读生成模型交叉熵的作用。相同阈值随后用于各自的普通干扰和迁移图。采样距离指原输入特征与八份条件采样特征均值间的均方距离。",
            attribution(t),
            "## 保存为 8 位后仍然判错的输入",
            "先用原有浮点图核对成功，再在取整后仍错的子集上逐张比较。后两列只差存储表示，使用原先固定的同一条报警线。这个分组依赖标签，只用于解释。",
            t.quantized(),
            "## 多次训练的检出与误报范围",
            "五种网络各做三次独立初始化，训练样本、评价图与测量时使用的随机数固定。各自用同一批正常图重算阈值，只核原先列出的八组。普通图、未见车和均匀噪声栏是误报，其余是检出，单位为百分比。区域同向性无需训练，三次读数相同。",
            t.seeds(),
            "## 哪一部分在起作用",
            "以下是预先保存的简化分数和对照，不参与选择主模型。两套 JPEG 对照中都限制压缩差值可朝正负方向改变，分块变号还计算与六次随机变号的能量比。",
            t.direct(EXTRA),
            "最后一张表是机制诊断，表中数值不代表检出率。第一列看原输入在自身和八张重采样版本中离九张特征均值最远的比例。补偿两列是补偿后与补偿前的平均响应能量比，越小代表越容易补偿。方向两列是处理前后深层平均变化能量之比，低于 100% 表示学习方向比相应对照更稳定。",
            t.mechanical(),
            "## 本地记录",
            f"阈值固定于 {ck['at']}。脚本、普通图划分、网络版本和原始输入均记录了摘要。包含普通图的检测器拟合、开发与校准按父场景分开。分类器曾在同一数据集训练，旧图也在过去多轮选题中使用过。此次为单分类器预检，未评价检测器已知时的表现。",
            "[原始指标 CSV](../../outputs/20261229_六种主动干预预检/results/detail.csv) · [各条件平均值](../../outputs/20261229_六种主动干预预检/results/summary.csv) · [同底图来源对照](../../outputs/20261229_六种主动干预预检/results/source_match.csv) · [分类恢复分组](../../outputs/20261229_六种主动干预预检/results/recovery.csv) · [独立计数复核](../../outputs/20261229_六种主动干预预检/results/numeric_check.json)",
        ]
    )
    md = "\n\n".join(facts) + "\n"
    (HERE / "检测指标.md").write_text(md, encoding="utf-8", newline="\n")
    print("\n\n".join(facts[:7]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    if args.partial:
        brief()
    elif args.direct:
        export(compact=True)
    else:
        export(compact=True)
        export()
        compile_report()
