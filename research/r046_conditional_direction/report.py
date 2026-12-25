"""Offline research brief with accessible CSS selectors. No scripts or external requests."""

from html.parser import HTMLParser
import numpy as np

from study import HERE, OUT, MODELS, TAGS, require
from verify import frame

MODEL = dict(zip(["mean", *MODELS], ["模型均值", "ResNet18", "VGG19", "MobileNetV1", "ViT-Tiny/16"]))
METRICS = {"tpr": "固定阈值检出率", "tpr_roc5": "同误报上限检出率",
           "auroc": "AUROC", "tpr_all": "全部输出报警率", "tpr17": "17° 校准检出率"}
METHOD = {"standard": "标准化投影", "proj": "未标准化投影", "phase_standard": "同频谱随机方向",
          "gap_change": "去噪前后分差变化", "noise_gap": "加噪前后分差变化",
          "pixel": "像素残差均方", "grad": "梯度长度", "low_margin": "原始分差小",
          "low_confidence": "最大概率低", "other_standard": "另一模型的方向"}
HEAD = ["FGSM<br>4/255", "PGD<br>4/255", "AA<br>4/255", "FGSM<br>8/255", "PGD<br>8/255",
        "AA<br>8/255", "CW", "DeepFool"]
NOTES = {
    "tpr": "对应另一折正常图校准的阈值。只统计原图分类正确、受扰后误分的共同样本。数字越大，检出越多。",
    "tpr_roc5": "使用测试正常图确定实际误报不超过 5% 时的检出上限，仅比较排序能力，无法直接用于部署。",
    "auroc": "以成功样本为正例，以各条件相同底图范围的全部正常图为负例。以百分数表示，50 接近随机排序。",
    "tpr_all": "分母为全部缓存输出，包括未改变分类的图和原本就错分的图。",
    "tpr17": "只用 409 张 17° 备用正常图定阈值，直接在 15° 评价。尤其要对照此时的实际误报。"
}


def pct(v):
    return "—" if not np.isfinite(v) else f"{v*100:.2f}"


def box(v, negative=False, heavy=False):
    if not np.isfinite(v):
        return '<td class="muted">—</td>'
    alpha = min(.21, .008 + (.48 if negative else .19)*v)
    rgb = "183,71,31" if negative else "0,125,108"
    attr = ' class="strong"' if heavy else ""
    return f'<td{attr} style="background:rgba({rgb},{alpha:.3f})">{pct(v)}</td>'


def grid(title, columns, rows, cls=""):
    head = "".join(f"<th scope='col'>{k}</th>" for k in columns)
    return (f'<div class="scroll"><table class="{cls}"><thead><tr><th scope="col">{title}</th>'
            + head + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def tr(title, cells, accent=False):
    tag = ' class="main"' if accent else ""
    return f'<tr{tag}><th scope="row">{title}</th>' + "".join(cells) + "</tr>"


def options(name, labels):
    return "".join(f'<input id="{name}{i}" name="{name}" type="radio"'
                   + (" checked" if i == 0 else "") + f'><label for="{name}{i}">{title}</label>'
                   for i, title in enumerate(labels))


def choices(metrics, normal):
    out, rules = [], []
    for i, model in enumerate(MODEL):
        df = metrics if model == "mean" else metrics[metrics.model == model]
        neg = normal if model == "mean" else normal[normal.model == model]
        for j, key in enumerate(METRICS):
            id_ = f"panel{i}_{j}"
            rules.append(f"#m{i}:checked ~ #k{j}:checked ~ #{id_}" + "{display:block}")
            mat = df.groupby(["method", "tag"])[key].mean().unstack().reindex(columns=TAGS)
            rows = []
            for label, name in METHOD.items():
                v = mat.loc[label].to_numpy()
                av = v.mean()
                row = [box(a) for a in v] + [box(av, heavy=True)]
                rows.append(tr(name, row, label == "standard"))
            result = grid("方法 · %", [*HEAD, "八项均值"], rows, "scores")
            sub = df[df.method == "standard"]
            n = sub.set_index("tag").groupby(level=0)[["successful", "alarms", "n"]].sum().loc[TAGS]
            stats = [tr(k, [f"<td>{int(v):,}</td>" for v in n[col]] + [f"<td>{int(n[col].sum()):,}</td>"])
                     for k, col in [("缓存输出", "n"), ("共同成功", "successful"), ("固定阈值检出", "alarms")]]
            counts = grid("条件", [*HEAD, "合计"], stats, "scores")
            r = []
            field = "fpr17" if key == "tpr17" else "fpr"
            for label in ["standard", "proj", "phase_standard", "gap_change", "pixel", "low_margin"]:
                q = neg[neg.method == label].groupby("role")[field].mean()
                r.append(tr(METHOD[label], [box(q[k], True) for k in
                        ["normal", "normal_correct", "normal_wrong", "normal_two", "external", "external_correct"]]))
            normals = grid("正常图误报 · %", ["常规全部", "常规分对", "常规错分", "常规两车型",
                                             "未见车辆", "未见车分对"], r)
            focus = ("17° 备用校准" if field == "fpr17" else "15° 另一折校准")
            out.append(f'<section class="panel" id="{id_}"><p>{NOTES[key]}</p>{result}'
                       f'<p class="small">AA 表示 AutoAttack。另一模型的方向只测了四项，未填值的条件不参与比较。</p>'
                       f'<h3>正常图误报率 <small>{focus}</small></h3>{normals}'
                       f'<p class="small">常规两车型只包含 BMP2 和 T72。未见车辆也仅限这两个车型，共 12 个序列。</p>'
                       f'<details><summary>查看标准化投影的原始计数 · 15° 分场景校准</summary>{counts}'
                       '<p>计数按模型和条件相加，同一底图会重复。主表按模型和条件等权。</p></details></section>')
    return options("m", MODEL.values()) + "<hr>" + options("k", METRICS.values()) + "".join(out), rules


def comparison():
    d = frame("intervals")
    z = d[(d.reference == "proj") & (d.group == "eight") & (d.protocol == "fixed")].set_index("model")
    f = frame("variance")
    f = f[(f.direction == "decision") & (f.role == "normal")].set_index("model")
    u = frame("score_diagnostics").query("tag=='normal'").set_index("model")
    rows = []
    for key in MODELS:
        r, v = z.loc[key], f.loc[key]
        values = [pct(r.tpr), pct(r.baseline), f"{r.difference*100:+.2f}",
                  f"[{r.diff_low*100:+.2f}, {r.diff_high*100:+.2f}]", f"{v.scale_factor:.3f}",
                  f"{u.loc[key,'rank_agreement']:.4f}", pct(v.flip_correct)]
        rows.append(tr(MODEL[key], [f"<td>{a}</td>" for a in values]))
    return grid("分类器", ["标准化 %", "未除方差 %", "差值", "差值的 95% 区间", "正常均分",
                         "排序相关", "由对变错 %"], rows)


def extras():
    path = OUT / "secondary_summary.csv"
    if not path.exists() or not (OUT / "runtime_summary.csv").exists():
        return ""
    a = frame("secondary_summary")
    b = frame("summary")
    rows = []
    for key in MODELS:
        four = a[a.model == key].set_index("method")
        eight = b[b.model == key].set_index("method")
        cells = [box(t.loc[k, "eight"]) for t in [four, eight] for k in ["standard", "proj"]]
        cells += [box(t.loc["standard", "normal"], True) for t in [four, eight]]
        rows.append(tr(MODEL[key], cells))
    left = grid("分类器", ["4 标准化", "4 未除方差", "8 标准化", "8 未除方差", "4 常规误报", "8 常规误报"], rows)
    q = frame("quantized")
    q = q[q.method == "standard"].groupby("tag")
    totals = q[["before", "common"]].sum()
    rates = q[["tpr_before_common", "tpr_after_common"]].mean()
    lab = ["FGSM 4", "PGD 4", "AA 4", "FGSM 8", "PGD 8", "AA 8", "CW", "DeepFool"]
    rows = []
    for name, key in zip(lab, TAGS):
        r = totals.loc[key]
        rows.append(tr(name, [f"<td>{int(r.before):,}</td>", f"<td>{int(r.common):,}</td>",
                             box(r.common/r.before), box(rates.loc[key, "tpr_before_common"]),
                             box(rates.loc[key, "tpr_after_common"])]))
    right = grid("攻击条件", ["原成功数", "共同成功数", "保留率 %", "量化前检出 %", "量化后检出 %"], rows)
    return ('<h2>补充验证</h2><h3>改变人工噪声尺度</h3>' + left +
            '<p class="small">4 和 8 分别代表人工噪声标准差 4/255、8/255。开发集选定 8/255，较小尺度是查看主模型结果后追加的诊断。各自独立校准。</p>'
            '<h3>统一 8 位量化</h3>' + right +
            '<p class="small">只在量化前后仍成功的共同样本上算检出，先逐模型统计再等权平均。原成功数和共同成功数跨模型求和。</p>')


def make_report():
    metrics, normal = frame("metrics"), frame("normal")
    require(metrics[metrics.method == "standard"].successful.sum() == 67391, "success total")
    panels, rules = choices(metrics, normal)
    output = (HERE / "brief.html").read_text("utf-8")
    for field, val in {"PANELS": panels, "RULES": "\n".join(rules), "VARIANCE": comparison(),
                       "EXTRAS": extras()}.items():
        output = output.replace("@@" + field + "@@", val)
    require("@@" not in output, "template fields")
    dest = OUT / "单图检测结果.html"
    dest.write_text(output, "utf-8")
    return dest


class ReportCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}
        self.panel = self.row = self.cell = None

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "section" and attr.get("class") == "panel":
            self.panel = attr["id"]
            self.values[self.panel] = []
        if self.panel and tag == "tr":
            self.row = []
        if self.panel and tag == "td":
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == "section":
            self.panel = None
        if self.panel and tag == "td":
            self.row.append(self.cell)
            self.cell = None
        if self.panel and tag == "tr" and self.row:
            self.values[self.panel].append(self.row)


def verify_report(path):
    html = path.read_text("utf-8")
    doc = ReportCheck()
    doc.feed(html)
    require(len(doc.values) == len(MODEL)*len(METRICS), "report size")
    raw = frame("metrics")
    cells = 0
    for i, model in enumerate(MODEL):
        for j, field in enumerate(METRICS):
            panel = f"panel{i}_{j}"
            require(f"#m{i}:checked ~ #k{j}:checked ~ #{panel}" in html, panel)
            for m, method in enumerate(METHOD):
                df = raw[raw.method == method]
                if model != "mean":
                    df = df[df.model == model]
                vals = [df.loc[df.tag == tag, field].mean() for tag in TAGS]
                for k, z in enumerate(vals + [np.mean(vals)]):
                    displayed = doc.values[panel][m][k]
                    require((displayed == "—" and np.isnan(z)) or
                            (displayed != "—" and abs(float(displayed)-100*z) <= .00500001),
                            (panel, method, k))
                    cells += 1
    print("verified displayed rates", cells, path)


if __name__ == "__main__":
    verify_report(make_report())
