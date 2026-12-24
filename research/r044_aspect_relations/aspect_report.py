"""Export only single-image azimuth results from the previously verified tables."""

from html import escape
import pandas as pd
import numpy as np
from settings import DEST, HERE, MODELS, TAGS, require
from catalog import ITEMS, ATTACK_NAMES, MODEL_NAMES

TITLE = "单图方位方法对比"
FAMILIES = dict(
    anchors="已有方位子空间", relation="跨层邻域关系", curve="连续方位曲线", nulls="随机对照"
)
METRICS = dict(tpr="检出率 (%)", auc="AUROC", tpr5="TPR@5% (%)")
KEYS = [k for k, v in ITEMS.items() if v["family"] in FAMILIES and v["views"] == 1]


def read(name):
    data = pd.read_csv(DEST / (name + ".csv"), encoding="utf-8-sig")
    return data.loc[data.method.isin(KEYS)].copy()


def options(items):
    return "".join(f'<option value="{k}">{escape(v)}</option>' for k, v in items.items())


def export():
    data = read("metrics")
    require(len(data) == len(KEYS) * len(MODELS) * len(TAGS), "complete source")
    require(not data.duplicated(["method", "model", "attack"]).any(), "duplicate rows")
    np.testing.assert_allclose(data.tpr, 100 * data.tp / data.pos)
    np.testing.assert_allclose(data.fpr, 100 * data.fp / data.n)
    data["category"] = data.method.map(lambda k: FAMILIES[ITEMS[k]["family"]])
    data["description"] = data.method.map(lambda k: ITEMS[k]["note"])
    ext = read("external").rename(
        columns={"n": "external_n", "fp": "external_fp", "fpr": "external_fpr"}
    )
    data = data.merge(
        ext[["model", "method", "external_n", "external_fp", "external_fpr"]],
        on=["model", "method"],
        how="left",
        validate="many_to_one",
    )
    keep = "model category method display attack pos tp tpr auc tpr5 fpr5 n fp fpr wrong wrong_fp fpr_wrong external_n external_fp external_fpr description".split()
    data[keep].to_csv(DEST / (TITLE + ".csv"), encoding="utf-8-sig", index=False)
    rows = []
    for metric in METRICS:
        table = read("matrix_" + metric).set_index(["model", "method"])
        for model in MODEL_NAMES:
            subset = data if model == "macro" else data[data.model == model]
            values = subset.groupby(["method", "attack"])[metric].mean().unstack()
            for key in KEYS:
                meta = ITEMS[key]
                q = table.loc[(model, key)]
                vals = values.loc[key, TAGS].to_numpy()
                np.testing.assert_allclose(vals, q[TAGS].to_numpy(float))
                np.testing.assert_allclose(
                    [vals[:6].mean(), vals[6:].mean(), vals.mean()],
                    q[["six", "l2", "all"]].to_numpy(float),
                )
                family = meta["family"]
                title = escape(meta["display"])
                row = [
                    f'<tr data-model="{model}" data-metric="{metric}" data-family="{family}" hidden>',
                    f'<th><details><summary>{title}</summary>{escape(meta["note"])}</details></th>',
                ]
                for attr in [*TAGS, "six", "l2", "all", "fpr", "fpr_wrong", "external"]:
                    n = 4 if metric == "auc" and attr not in ("fpr", "fpr_wrong", "external") else 2
                    s = "—" if pd.isna(q[attr]) else f"{q[attr]:.{n}f}"
                    row.append(f"<td>{s}</td>")
                rows.append("".join(row) + "</tr>")
    cols = [v.replace("AutoAttack", "AA").replace(" ", "<br>") for v in ATTACK_NAMES.values()]
    cols.extend(
        ["前六项", "后两项", "八项平均", "常规<br>误报 %", "误分<br>误报 %", "新车<br>误报 %"]
    )
    head = "".join("<th>" + s + "</th>" for s in cols)
    css = (HERE / "report.css").read_text("utf-8")
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MSTAR · {TITLE}</title><style>{css}
tbody th{{white-space:normal;min-width:240px;width:260px}}
td:nth-child(12){{background:#ddf1ee;font-weight:bold}}td:nth-child(15){{background:#fff1de}}
tbody details{{margin:0;border:none;font-size:13px;line-height:1.55}}tbody summary{{padding:0;color:var(--ink)}}
td{{min-width:60px}}.grid{{max-height:74vh}}@media print{{.grid{{max-height:none}}}}
@media(max-width:640px){{tbody th{{min-width:142px;width:142px}}}}
</style><header><div class="wrap"><div class="meta">MSTAR SOC　/　15°　/　2026-12-24</div>
<div class="headline"><h1>{TITLE}</h1><div class="links"><a href="{TITLE}.csv" download>逐项计数 CSV</a></div></div>
<p>每张待测图只用一次分类器前向。点开方法名可查看计算过程。</p></div></header>
<main class="wrap"><div id="tools"><label>分类器<select id="model">{options(MODEL_NAMES)}</select></label>
<label>指标<select id="metric">{options(METRICS)}</select></label>
<label>范围<select id="family"><option value="main">方位方法与基线</option>{options(FAMILIES)}</select></label>
<span id="total"></span></div><div class="grid"><table><thead><tr><th>检测方法</th>{head}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p class="note">前六项是两档预算下的 FGSM、PGD 和 AutoAttack（AA），后两项为 CW 和 DeepFool。检出率只计算底图分对、对应缓存图分错的样本，按模型和条件等权。常规误报用 2,425 张正常图，误分误报只看其中分类错误的图。新车误报用 2,967 张未见车辆图。横线表示原记录没有提供。</p>
<p class="note">各方法单独用正常图校准，主表目标误报为 5%。TPR@5% 在评价集上扫描阈值，仅用于比较排序。四个分类器使用同一批已存数据，未做自适应评价。</p></main>
<script>
function render(){{
 const get=id=>document.getElementById(id).value;
 const family=get('family');let n=0;
 for(const row of document.querySelectorAll('tbody tr')){{
   const d=row.dataset;
   row.hidden=d.model!==get('model')||d.metric!==get('metric')||(family==='main'?d.family==='nulls':family!==d.family);
   if(!row.hidden)n++;
 }}
 document.getElementById('total').textContent=n+' 行';
}}
document.getElementById('tools').addEventListener('change',render);render();
</script></html>"""
    require(
        not any(s in html for s in ("平移", "五视图", "四邻", "十三视图", "二阶差分")),
        "unexpected method",
    )
    (DEST / (TITLE + ".html")).write_text(html, encoding="utf-8")
    print(TITLE, len(KEYS), len(data), len(rows))


if __name__ == "__main__":
    export()
