"""生成可离线查看的逐攻击对照网页。中间预览仅列已完成并逐个核验的直接攻击。"""

import argparse
from html import escape
import json

import numpy as np
import pandas as pd

import base075 as b
import calibrate075 as cal
import measure075 as m
import score075 as sc
import audit075 as audit
from base075 import E, P, TARGETS, RULES, digest, check, read, OUT

TEMPLATE = b.HERE / "report.html.in"
PAGE = b.ROOT / P["report"] / "检测结果.html"
PREVIEW = OUT / "preview" / "直接攻击.html"
RULE_LABELS = {
    "K32": [
        "最近 32 张",
        "从预测类别中取方位最接近的 32 张。库从 2,334 张减到 512 张，正常图选中的最远一张与查询图的方位差中位数从 25° 增至约 111°。",
    ],
    "D20": [
        "动态 ±20°",
        "在最近的 5° 网格点两侧各取 20° 内的同类图，少于 4 张时补齐，超过 32 张时只留最近的 32 张。",
    ],
    "K8": ["最近 8 张", "每次从预测类别中取方位最接近的 8 张。"],
    "K4": ["最近 4 张", "每次从预测类别中取方位最接近的 4 张。"],
}


def direct():
    cal.frozen()
    details = []
    for t in TARGETS:
        if not sc.filename(t, "direct").with_suffix(".json").exists():
            continue
        panel, neg = m.metric_pairs(t, "direct")
        for tag, pos in panel.items():
            record = list(m.rows(t, tag, pos, neg))
            for a, source, controls in zip(
                np.array_split(np.arange(len(record)), len(pos)), pos, neg, strict=True
            ):
                for i, p, n in zip(a, source, controls, strict=True):
                    np.testing.assert_allclose(
                        [record[i]["auc"], record[i]["tpr"]], audit.roc(p, n), atol=1e-10, rtol=0
                    )
            details.extend(record)
        print(t, "verified", flush=True)
    check(details, "no direct reports")
    preview = m.publish(m.aggregate(pd.DataFrame(details)))
    PREVIEW.parent.mkdir(exist_ok=True, parents=True)
    (PREVIEW.parent / "直接攻击.csv").write_bytes(m.csv_bytes(preview))
    return preview


def final():
    info = read(audit.VERIFIED)
    check(
        info["audit"] == digest(b.HERE / "audit075.py") and info["measured"] == audit.verified_tables(),
        "ROC audit",
    )
    appendix = OUT / "archive_check"
    old = read(appendix / "verified.json")
    check(old["sha256"] == digest(appendix / "MobileNetV1_存档成功样本复核.csv"), "archive")
    check(old["main"] == digest(sc.ev.LOCK), "archive input")
    for name, sha in old["code"].items():
        check(digest(b.HERE / name) == sha, name)
    paired = read(OUT / "paired" / "checked.json")
    check(paired["sha256"] == digest(OUT / "paired" / "512张相对完整库_直接攻击_场景重抽样.csv"), "paired")
    compare = read(OUT / "comparison" / "verified.json")
    for name, sha in compare["outputs"].items():
        check(digest(OUT / "comparison" / name) == sha, name)
    for extra in (paired, compare):
        check(extra["inputs"] == digest(sc.ev.LOCK), "diagnostics input")
        for name, sha in extra["code"].items():
            check(digest(b.HERE / name) == sha, name)
        for t, sha in extra["scores"].items():
            check(digest(sc.filename(t, "direct")) == sha, t)
    return audit.table(m.CSV.name)


def attack(tag):
    labels = m.key_names("resnet18", tag)
    method = labels["攻击方法"]
    return method if tag in ("cw", "deepfool") else method + " " + labels["扰动预算"]


def value(x):
    if pd.isna(x):
        return None
    check(0 <= x <= 100, "metric")
    return float(f"{x:.9f}")


def bundle(df, preview):
    models = {k: v["name"] for k, v in TARGETS.items() if k in set(df.target)}
    check(len(models) == len(TARGETS) or preview, "missing target")
    indexed = df.set_index(["target", "tag", "近邻规则", "总张数"], verify_integrity=True)
    sizes = P["sizes"]
    grid = {}
    used = 0
    for target in models:
        data = {}
        for tag in E["direct"] if preview else b.groups(target):
            record = {}
            for rule in RULES:
                keys = [(target, tag, rule, n) for n in sizes]
                v = indexed.loc[keys]
                check(v["成功样本数"].nunique() == 1 and v["误报数"].eq(23).all(), "denominator")
                n = int(v["成功样本数"].iloc[0])
                check(record.setdefault("n", n) == n, "denominator by rule")
                record[rule] = [
                    [value(x), value(y)] for x, y in v[[m.AUC, m.TPR]].itertuples(index=False, name=None)
                ]
                used += len(v)
            data[tag] = record
        grid[target] = data
    check(used == len(df) and list(RULE_LABELS) == list(RULES), "missing cell")
    return dict(
        sizes=sizes,
        models=models,
        attacks={t: attack(t) for t in E["direct"]},
        rules=RULE_LABELS,
        transfer=not preview,
        transferTags=E["transfer"],
        data=grid,
    )


def link(file, label):
    return '<a href="' + escape(file) + '" download>' + escape(label) + "</a>"


def render(df, preview):
    data = bundle(df, preview)
    body = TEMPLATE.read_text(encoding="utf-8")
    root = "../../../" + P["output"] + "/"
    download = "直接攻击.csv" if preview else root + "results/" + m.CSV.name
    appendix = (
        ""
        if preview
        else (
            "<p>本轮统一用 CPU 单精度重算，ResNet18 的少数结果与旧版略有差异。MobileNetV1 的 DeepFool 存档中有 328 张成功，重放后仍成功 252 张。两种统计口径下，从完整库减到 512 张时，最近 32 张规则的 TPR 分别下降 13.57 和 14.29 个百分点。</p>"
            "<nav>"
            + link(root + "results/同底图_直接攻击.csv", "四个目标共同成功的底图对照（CSV）")
            + link(root + "paired/512张相对完整库_直接攻击_场景重抽样.csv", "512 张与完整库的差值区间（CSV）")
            + link(root + "archive_check/MobileNetV1_存档成功样本复核.csv", "MobileNetV1 存档复核（CSV）")
            + "</nav>"
        )
    )
    intro = (
        "仅列出已完成并核验的直接攻击，迁移结果见完整报告。"
        if preview
        else "MSTAR 方位子空间检测。每行从左到右缩小参考库，切换攻击来源可看迁移结果。"
    )
    content = {
        "bundle": json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        "intro": intro,
        "download": link(download, "下载逐攻击指标（CSV）"),
        "foot": appendix,
    }
    for name, text in content.items():
        tag = "{{" + name + "}}"
        check(body.count(tag) == 1, name)
        body = body.replace(tag, text)
    if preview:
        if PAGE.exists():
            body = body.replace(
                "迁移结果见完整报告。",
                '迁移结果见<a href="../../../docs/studies/20261230_参考图张数与逐攻击检测/检测结果.html">完整报告</a>。',
            )
        body = body.replace(
            "../20261230_方位子空间参考稀疏性/", "../../../docs/studies/20261230_方位子空间参考稀疏性/"
        )
    check("{{" not in body and "NaN" not in body, "template")
    return body.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check(not (args.check and args.preview), "final check only")
    b.startup()
    frame = direct() if args.preview else final()
    page = PREVIEW if args.preview else PAGE
    data = render(frame, args.preview)
    if args.check:
        check(page.read_bytes() == data, "HTML changed")
    else:
        page.parent.mkdir(exist_ok=True, parents=True)
        tmp = page.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(page)
    print(page, len(frame), "rows", digest(page))


if __name__ == "__main__":
    main()
