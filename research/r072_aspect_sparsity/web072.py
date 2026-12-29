"""从已核验表格生成本地静态报告。"""

import argparse
from html import escape
from pathlib import Path

import numpy as np

import audit072 as audit
from measure072 import DEST, f, G, check, read, digest, TESTS

PAGE = f.ROOT / "docs" / "studies" / f.OUT.name / "检测结果.html"
SOURCE = Path(__file__).with_name("report.html.in")
RULES = {
    "K1": "固定 1 张",
    "K2": "固定 2 张",
    "K4": "固定 4 张",
    "K8": "固定 8 张",
    "K16": "固定 16 张",
    "K32": "固定 32 张",
    "K64": "固定 64 张",
    "Typical": "每库固定",
    "D10": "动态 10°",
    "D20": "动态 20°",
    "D30": "动态 30°",
    "Tight": "20° 不补齐",
    "All": "同类全取",
}
FIELDS = ["direct", "edge", "vgg", "vit", "external"]
NAMES = ["直接八项", "CW / DF", "VGG19", "ViT", "未见车误报"]
GAPS = [0, 1, 2, 3, 4, *G["exclusions"]]
BUDGETS = [2334, *G["sizes"]]


def fmt(v):
    if isinstance(v, (float, np.floating)):
        check(np.isfinite(v), "nonfinite")
        return f"{v:.1f}"
    return escape(str(v))


def table(title, head, rows, mark=()):
    text = [
        f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(title)}">',
        f'<table aria-label="{escape(title)}"><thead><tr>',
    ]
    text += ['<th scope="col">' + escape(t) + "</th>" for t in head]
    text.append("</tr></thead><tbody>")
    for row in rows:
        check(len(row) == len(head), title)
        flag = ' class="mark"' if row[0] in mark else ""
        text.append(
            f'<tr{flag}><th scope="row">{fmt(row[0])}</th>'
            + "".join(f"<td>{fmt(x)}</td>" for x in row[1:])
            + "</tr>"
        )
    text.append("</tbody></table></div>")
    return "\n".join(text)


def line_chart(gap):
    select = [0, 5, 10, 20, 30, 45, 60]

    def x(g):
        return 48 + g * 10

    def y(value):
        return 218 - value * 2.4

    ochre, teal = "#b54a24", "#006f62"
    parts = [
        '<svg viewBox="0 0 756 258" role="img" aria-labelledby="title desc" xmlns="http://www.w3.org/2000/svg">',
        '<title id="title">移除近方位图与等量随机删图的 ViT 迁移检出率</title>',
        '<desc id="desc">移除角差小于 20° 的参考图后检出率为 46.8%，等量随机移除为 74.2%。纵轴以百分数表示。</desc>',
    ]
    for value in [0, 20, 40, 60, 80]:
        p = y(value)
        parts.extend(
            [
                f'<path d="M48 {p}H648" stroke="#d6e0e3"/>',
                f'<text x="34" y="{p + 5}" text-anchor="end">{value}</text>',
            ]
        )
    for g in select:
        parts.append(f'<text x="{x(g)}" y="242" text-anchor="middle">{g}°</text>')
    parts.append('<text class="radius" x="746" y="242" text-anchor="end">排除半径</text>')
    parts.append(f'<path d="M{x(20)} 19V218" stroke="#8e9da3" stroke-dasharray="3 5"/>')
    for control, color in [(True, teal), (False, ochre)]:
        vals = {g: gap(g, "Random" if control and g else "K32").vit for g in select}
        points = " ".join(f"{x(g)},{y(v):.2f}" for g, v in vals.items())
        dash = ' stroke-dasharray="8 5"' if control else ""
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3"{dash} fill="none"/>')
        for g, v in vals.items():
            parts.append(f'<circle cx="{x(g)}" cy="{y(v):.2f}" r="3.7" fill="{color}"/>')
            if g in (20, 60):
                dy = 5 if g == 60 else (-12 if control else 23)
                dx = 11 if g == 60 else 9
                parts.append(
                    f'<text x="{x(g) + dx}" y="{y(v) + dy:.2f}" style="fill:{color};font-weight:700">{v:.1f}%</text>'
                )
    return "".join(parts) + "</svg>"


def compile_page():
    verified = read(DEST / "verified.json")
    check(
        verified["audit"] == digest(DEST / "audit.json")
        and verified["script"] == digest(Path(audit.__file__)),
        "audit required",
    )
    source = audit.check_reports()
    saved = source["averages"].set_index(
        ["family", "n", "rule", "gap", "offset", "mode"], verify_integrity=True
    )

    def row(n=2334, rule="K32", gap=0, bias=0, mode="equal", family=None):
        if not family:
            family = ("fine" if 0 < gap < 5 else "full") if n == 2334 else "nested"
        return saved.loc[(family, n, rule, gap, bias, mode)]

    def gap(g, rule="K32", mode="equal"):
        return row(rule=rule, gap=g, mode=mode)

    def values(v, cols=FIELDS):
        return [v[k] for k in cols]

    def metrics(title, pairs, labels=None, keys=None, mark=()):
        return table(
            title,
            ["设定", *(labels or NAMES)],
            [[label, *values(r, keys or FIELDS)] for label, r in pairs],
            mark,
        )

    def heading(n):
        return f"{n:,}"

    expected = [
        (row(), [89.08, 56.31, 79.32, 74.49, 36.84]),
        (gap(20), [82.21, 30.62, 61.43, 46.80, 19.82]),
        (row(512, "D20"), [85.56, 43.48, 66.18, 55.88, 24.23]),
        (row(512, "K8"), [85.83, 44.05, 67.36, 58.86, 25.99]),
        (row(mode="fixed"), [87.88, 51.65, 74.64, 69.29, 29.30]),
    ]
    for r, nums in expected:
        np.testing.assert_allclose(values(r), nums, rtol=0, atol=0.00501)
    parts = {"plot": line_chart(gap)}

    def missing(g):
        return f"＜{g}°" if g else "不移除"

    sections = [0, 1, 5, 10, 20, 30, 60]
    parts["gaps"] = table(
        "缺图半径与迁移检出率",
        ["移除范围", "CW / DF", "VGG19", "ViT", "随机移除 · ViT"],
        [
            [missing(g), *values(gap(g), ["edge", "vgg", "vit"]), gap(g, "Random" if g else "K32").vit]
            for g in sections
        ],
        ["＜20°"],
    )
    parts["all_gaps"] = table(
        "等量随机移除对照",
        ["移除范围", "CW / DF", "随机对照", "VGG19", "随机对照", "ViT", "随机对照"],
        [
            [
                missing(g),
                *[
                    x
                    for k in ("edge", "vgg", "vit")
                    for x in (gap(g)[k], gap(g, "Random" if g else "K32")[k])
                ],
            ]
            for g in GAPS
        ],
        ["＜20°"],
    )
    parts["dynamic_gaps"] = table(
        "删近角后调整近邻数",
        ["移除范围", "32 张 · ViT", "8 张 · ViT", "动态 · ViT", "动态 · VGG19", "动态 · CW / DF"],
        [
            [
                missing(g),
                gap(g).vit,
                gap(g, "K8").vit,
                gap(g, "D20").vit,
                gap(g, "D20").vgg,
                gap(g, "D20").edge,
            ]
            for g in [0, *G["exclusions"]]
        ],
    )
    shift = source["shift"]
    drift = shift[(shift.rule == "K32") & (shift.bias == 0)].set_index("gap")
    angles = shift[(shift.rule == "K32") & (shift.gap == 0)].groupby("offset").within_5.mean()
    parts["bias"] = table(
        "给定方位误差",
        ["固定偏差", "仍有 5° 内参考", "CW / DF", "VGG19", "ViT", "未见车误报"],
        [[f"{b}°", angles[b], *values(row(bias=b), FIELDS[1:])] for b in [0, *G["angle_biases"]]],
    )
    parts["near"] = metrics(
        "512 张固定和动态近邻",
        [(RULES[k], row(512, k)) for k in ("K32", "K8", "Typical", "D20", "All")],
        mark=["动态 20°"],
    )
    parts["all_near"] = table(
        "512 张的所有预设规则",
        ["规则", "平均张数", "最远角差中位数", "直接八项", "CW / DF", "VGG19", "ViT", "未见车误报"],
        [
            [label, row(512, k).k_mean, f"{row(512, k).grid_far_med:.1f}°", *values(row(512, k))]
            for k, label in RULES.items()
        ],
    )
    parts["old"] = metrics(
        "上轮原 512 张参考库",
        [(f"上轮 · {RULES[k]}", row(512, k, family="old512")) for k in ("K32", "K8", "D20")],
    )
    paired = source["paired"].set_index(["contrast", "mode", "metric"])
    pairs = []
    for comp, label in [("K32", "动态减固定 32"), ("K8", "动态减固定 8"), ("Typical", "动态减每库固定")]:
        for k, metric in zip(FIELDS[1:], NAMES[1:], strict=True):
            v = paired.loc[(f"n512_D20_vs_{comp}", "equal", k)]
            pairs.append(
                [
                    label,
                    metric,
                    f"{v.delta:+.2f}",
                    f"[{v.lo:+.2f}, {v.hi:+.2f}]",
                    f"{v.minimum:+.2f} 至 {v.maximum:+.2f}",
                ]
            )
    parts["pairs"] = table("512 张配对差值", ["比较", "指标", "平均差", "95% 区间", "换库差值范围"], pairs)
    rows = [["2,334 · 固定", 32, "—", *values(row())]]
    for n in BUDGETS:
        v = row(n, "D20")
        below = f"{v.outside20:.1f}%" if n >= 40 else "—"
        rows.append([heading(n), v.k_mean, below, *values(v)])
    parts["sizes"] = table("参考库规模与检出率", ["总张数", "平均取图", "需补图", *NAMES], rows, ["512"])

    def budgets(family, title):
        s = G["refit"] if family == "refit" else G["sizes"]
        col = "重估" if family == "refit" else "均匀"
        base = "固定" if family == "refit" else "随机"
        return table(
            title,
            ["总张数", *[p + " · " + m for m in NAMES[1:] for p in (base, col)]],
            [
                [
                    heading(n),
                    *[
                        x
                        for key in FIELDS[1:]
                        for x in (row(n, "D20")[key], row(n, "D20", family=family)[key])
                    ],
                ]
                for n in s
            ],
            ["512"],
        )

    parts["uniform"] = budgets("uniform", "均匀采集与随机抽库")
    parts["refit"] = budgets("refit", "子集重估与固定全库 PCA")

    def three(r):
        return " / ".join(fmt(r[k]) for k in ["edge", "vgg", "vit"])

    parts["matrix"] = "".join(
        table(
            title,
            ["库中总张数", *[RULES[k] for k in group]],
            [[heading(n), *[three(row(n, k)) for k in group]] for n in BUDGETS],
            ["512"],
        )
        for title, group in [
            ("固定 1 至 8 张", ["K1", "K2", "K4", "K8"]),
            ("大邻域", ["K16", "K32", "K64", "All"]),
            ("动态角度窗口", ["D10", "D20", "D30"]),
            ("补图与固定数量", ["D20", "Tight", "Typical"]),
        ]
    )
    configs = [
        ("完整库 · 32 张", {}),
        ("完整库 · 动态", {"rule": "D20"}),
        ("完整库 · 同类全取", {"rule": "All"}),
        ("1,600 · 动态", {"n": 1600, "rule": "D20"}),
        ("1,024 · 动态", {"n": 1024, "rule": "D20"}),
        ("512 · 32 张", {"n": 512}),
        ("512 · 8 张", {"n": 512, "rule": "K8"}),
        ("512 · 动态", {"n": 512, "rule": "D20"}),
        ("320 · 动态", {"n": 320, "rule": "D20"}),
        ("160 · 动态", {"n": 160, "rule": "D20"}),
        ("80 · 动态", {"n": 80, "rule": "D20"}),
        ("缺 20° · 32 张", {"gap": 20}),
    ]
    parts["fixed"] = metrics(
        "独立正常校准后实测",
        [(label, row(**cfg, mode="fixed")) for label, cfg in configs],
        ["普通误报", *NAMES],
        ["normal", *FIELDS],
        mark=["512 · 动态"],
    )
    parts["drift"] = table(
        "更换参考条件后的普通图误报",
        ["移除范围", "原阈值误报数", "原阈值误报率", "重新校准误报率", "4 次误报 · ViT"],
        [
            [
                missing(g),
                int(drift.at[g, "old_fp"]),
                drift.at[g, "old_fpr"],
                gap(g, mode="fixed").normal,
                gap(g, mode="equal1").vit,
            ]
            for g in GAPS
        ],
    )
    parts["benign"] = metrics(
        "良性扰动、自然错分和未见车误报",
        [(label, row(**cfg)) for label, cfg in configs],
        ["自然错分", "未见车判对", "均匀噪声", "高斯", "散斑", "亮度"],
        ["mistakes", "unseen_correct", "noise_8", "gaussian4", "speckle", "brightness"],
    )
    parts["auroc"] = metrics(
        "分组 AUROC",
        [(label, row(**cfg)) for label, cfg in configs],
        NAMES[:-1],
        ["auc_" + v for v in FIELDS[:-1]],
    )
    detail = source["detail"]
    tags = ["FGSM 4", "PGD 4", "AA 4", "FGSM 8", "PGD 8", "AA 8"]
    labels = ["直接 · " + x for x in tags + ["CW", "DeepFool"]] + [
        f"{src} · " + x for src in ("VGG19", "ViT") for x in tags
    ]
    plain = detail[(detail.bias == 0) & detail.tag.isin(TESTS)]
    by_attack = plain.groupby(["family", "n", "rule", "gap", "tag"])[["rows", "equal", "fixed"]].mean()
    for mode in ("equal", "fixed"):
        table_rows = []
        for tag, label in zip(TESTS, labels, strict=True):
            rates = []
            for kind, n, k, h in [
                ("full", 2334, "K32", 0),
                ("nested", 512, "K32", 0),
                ("nested", 512, "K8", 0),
                ("nested", 512, "D20", 0),
                ("full", 2334, "K32", 20),
            ]:
                item = by_attack.loc[(kind, n, k, h, tag)]
                rates.append(100 * item[mode] / item.rows)
            table_rows.append([label, int(item.rows), *rates])
        parts["attacks" if mode == "equal" else "deploy"] = table(
            "逐攻击检出率 · " + ("同误报" if mode == "equal" else "独立校准"),
            ["条件", "成功数", "全库 · 32", "512 · 32", "512 · 8", "512 · 动态", "缺 20°"],
            table_rows,
        )
    html = SOURCE.read_text(encoding="utf-8")
    for name, text in parts.items():
        key = "{{" + name + "}}"
        check(html.count(key) == 1, name)
        html = html.replace(key, text)
    check("{{" not in html and "<script" not in html, "template")
    return html


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    page = compile_page()
    if options.check:
        check(PAGE.read_text(encoding="utf-8") == page, "changed HTML")
    else:
        PAGE.parent.mkdir(parents=True, exist_ok=True)
        PAGE.write_text(page, encoding="utf-8", newline="\n")
    print(PAGE, len(page.encode("utf-8")), "bytes", page.count("<table "), "tables")
