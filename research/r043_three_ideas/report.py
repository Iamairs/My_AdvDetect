"""Build the offline report directly from the verified CSV files."""

from pathlib import Path
import csv
import json
import shutil
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "protocol.yaml").read_text("utf8"))
DEST = HERE.parents[1] / CFG["output"]
TAGS = CFG["conditions"]
LABELS = [
    "FGSM<br>4/255",
    "PGD<br>4/255",
    "AA<br>4/255",
    "FGSM<br>8/255",
    "PGD<br>8/255",
    "AA<br>8/255",
    "CW",
    "DeepFool",
]
GROUPS = [
    (
        "Idea 3　隐藏预测第一类",
        [
            ("masked_prob", "剩余类别推断 · 概率缺口"),
            ("masked", "删首类 · 马氏距离"),
            ("full", "完整输出 · 马氏距离"),
            ("msp", "低置信度（MSP）"),
            ("low_margin", "前两名分差小"),
        ],
    ),
    (
        "Idea 1　重构残差对分类的贡献",
        [
            ("direction", "残差方向余弦"),
            ("margin_gain", "前两名分差增量"),
            ("class_gain", "第一类得分增量"),
            ("logit_mse", "类别得分重构误差"),
            ("feature_mse", "深层特征重构误差"),
        ],
    ),
    (
        "Idea 2　细节残差的空间排列",
        [
            ("shuffle", "局部重排 · 4 次平均"),
            ("smooth", "直接平滑"),
            ("random", "同能量随机噪声 · 4 次平均"),
        ],
    ),
    (
        "已有方法　同一分类器与场景划分",
        [
            ("self_consensus", "五视图 · 固定尺度"),
            ("original", "方位子空间 · 第三轮"),
            ("CSRD", "CSRD"),
            ("LR", "LR · 历史实现"),
        ],
    ),
]


def rows(name):
    with (DEST / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


data = {(r["method"], r["attack"]): r for r in rows("metrics.csv")}
extra = {r["method"]: r for r in rows("external.csv")}


def cell(x, metric, tip="", avg=False):
    ratio = x if metric == "auc" else x / 100
    color = "196,89,34" if metric == "fp" else "0,154,134"
    text = f"{x:.4f}" if metric == "auc" else f"{x:.2f}"
    return (
        f'<td title="{tip}" class="{"avg" if avg else ""}" '
        f'style="background:rgba({color},{0.02+0.46*ratio:.3f})">{text}</td>'
    )


def table(metric):
    parts = [
        f'<section id="{metric}"' + (" hidden" if metric != "tpr" else "") + ">",
        '<div class="scroll"><table><thead><tr><th>方法</th>',
    ]
    cols = LABELS + [
        "前六项<br>平均",
        "八项<br>平均",
        "常规<br>误报 %",
        "误分类图<br>误报 %",
        "新车<br>误报 %",
    ]
    parts.extend(f"<th>{x}</th>" for x in cols)
    parts.append("</tr></thead><tbody>")
    for group, items in GROUPS:
        parts.append(f'<tr class="group"><th colspan="14">{group}</th></tr>')
        for key, title in items:
            marker = "<b>主</b>" if key in CFG["primary"] else ""
            parts.append(f'<tr data-method="{key}"><th>{title}{marker}</th>')
            records = [data[key, t] for t in TAGS]
            values = [float(r[metric]) for r in records]
            for r, value in zip(records, values):
                tip = {
                    "tpr": f'检出 {r["tp"]} / {r["pos"]} 张成功攻击',
                    "auc": f'正常 {r["n"]} 张 · 成功攻击 {r["pos"]} 张',
                    "tpr5": f'检出 {round(value*int(r["pos"])/100)} / {r["pos"]} · 实际误报 {float(r["fpr5"]):.2f}%',
                }[metric]
                parts.append(cell(value, metric, tip))
            for n in (6, 8):
                parts.append(cell(sum(values[:n]) / n, metric, "条件等权平均", True))
            r = records[0]
            parts.append(cell(float(r["fpr"]), "fp", f'{r["fp"]} / {r["n"]} 张正常图'))
            parts.append(
                cell(float(r["fpr_wrong"]), "fp", f'{r["wrong_fp"]} / {r["wrong"]} 张正常误分类图')
            )
            e = extra.get(key)
            parts.append(
                cell(float(e["fpr"]), "fp", f'{e["fp"]} / {e["n"]} 张新车图')
                if e
                else '<td title="历史记录无此项">—</td>'
            )
            parts.append("</tr>")
    return "".join(parts) + "</tbody></table></div></section>"


head = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MSTAR · 三种检测思路对比</title>
<style>
*{box-sizing:border-box}body{max-width:1450px;padding:0 22px;margin:24px auto 45px;color:#14354c;font:15px/1.65 "Microsoft YaHei",sans-serif}
h1{font-size:clamp(22px,2.4vw,30px);margin:3px 0 6px}small,b{font-weight:700;color:#007669}
p{margin:6px 0 10px;color:#425e70}a{color:#006e66;text-underline-offset:3px}
nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:15px 0 8px}
select,button{font:inherit;border:1px solid #9db5be;color:#16344b;padding:5px 12px;border-radius:6px;background:white;cursor:pointer}
select:focus,button:focus{outline:2px solid teal}nav span{font-size:13px;color:#547083}
.scroll{overflow:auto;border:1px solid #d5e0e6;border-radius:6px;margin:10px 0}
table{width:100%;border-spacing:0;font:14px/1.38 Arial,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
th,td{text-align:right;white-space:nowrap;padding:6px 9px;border-bottom:1px solid #dde7ea;border-right:1px solid #e1eaef}
th:first-child{text-align:left;position:sticky;left:0;background:#fff;font-weight:500;z-index:1}
thead th,thead th:first-child{background:#163951;color:#fff;font-weight:600}
tbody tr:not(.group):hover{outline:2px solid #177b76;outline-offset:-2px}
.group th:first-child{background:#edf4f7;font-size:13px;color:#254c62;font-weight:bold}
td.avg{font-weight:700;border-left:1px solid #aebfc8}
b{display:inline-block;background:#def4ef;border-radius:4px;padding:1px 5px;font-size:11px;margin-left:6px}
.note{font-size:13px}.focus tr[data-method]:not(:has(b)):not([data-method="self_consensus"]){display:none}
details{margin-top:12px;border-top:1px solid #d0dde4;padding:10px 0}summary{cursor:pointer;font-weight:600}strong{color:#14354c}
@media(max-width:800px){body{padding:0 10px}th,td{font-size:12px;padding:5px}th:first-child{white-space:normal;min-width:122px}}
</style></head><body>
<small>MSTAR　/　15°　/　ResNet18　/　2026-12-24　·　探索性实验</small>
<h1>三种检测思路与已有方法对比</h1>
<p>固定阈值下，三个主分数中检出率最高的是 Idea 3，但它把 55 张正常误分类图中的 50 张也判成了攻击。五视图在这批图上误报 2 张。</p>
<nav><select id="metric" aria-label="评价指标"><option value="tpr">固定阈值检出率 (%)</option>
<option value="auc">AUROC</option><option value="tpr5">误报 ≤ 5% 时的检出率 (%)</option></select>
<button id="toggle" aria-pressed="false">只看主方法与五视图</button>
<span>绿色越深检出指标越高　·　橙色越深误报越高　·　悬停查看计数</span></nav>
<p class="note" id="tip"></p>"""
tail = """
<p class="note">“主”标明实验前选定的分数。AA 为 AutoAttack。前六项各用 2,425 张底图，CW 和 DeepFool 各用 1,925 张。只把原图分对且攻击后分错的样本计入检出率分母，后两项取两次推理共同成功的样本。各条件等权。横线表示缺少历史结果。</p>
<p class="note">最右三列固定使用独立校准阈值。常规误报按全部 2,425 张正常图计算，误分类图是其中 55 张，新车为另外 2,967 张 BMP2、T72 图像，来自未见车辆序列，与常规图有共同采集场景。</p>
<details open><summary>三种想法的结果怎样理解</summary>
<p><strong>Idea 3</strong>　给每个候选类别训练一个逻辑回归模型。训练时对所有图去掉同一列，用剩余九类标准化得分推断车型。测试时只看删掉当前第一类的模型，取 1 减去它对该类的概率。换用同一种马氏距离，删首类后八项检出率从 73.83% 降到 69.34%。</p>
<p><strong>Idea 1</strong>　用前三个阶段的池化特征，经岭回归预测分类头前的 512 维表示。将实测值减预测值，计算它与第一名减第二名的权重方向之间的余弦。原假设预期攻击图余弦更高，实际八项平均 AUROC 只有 0.3177。直接用同一个回归器的特征重构误差，固定阈值检出率达到 76.01%。</p>
<p><strong>Idea 2</strong>　用 3×3 平滑核分离细节，在每个 8×8 块内按亮度和局部方差分组，在组内重排残差，重组后截断到 [0,1]。观察原预测类相对最强竞争类的领先幅度平均下降多少。重排只检出 6.09%，低于直接平滑的 8.48%。随机噪声对照在截断前按块匹配能量。重排和随机噪声各需额外四次前向。</p>
</details>
<details><summary>Idea 1 的事后配对检查</summary>
<p>同一个评价折内，将成功攻击图与不同底图的正常样本配对，前两名分差相差不超过 0.5，重构均方误差的较大值不超过较小值的 1.10 倍。各条件内不重复使用正常图。只用于解释现象，未修改检测分数或阈值。部分条件几乎没有可比样本。</p>
<div class="scroll"><table><thead><tr><th>条件</th><th>成功攻击</th><th>配对数</th><th>攻击图方向分更高</th><th>配对差中位数</th></tr></thead><tbody>"""
foot = """</tbody></table></div></details>
<details><summary>划分、阈值与结果文件</summary>
<p>线性幅度 MSTAR，分类器冻结。按场景把正常数据分为 796、811、818 张三折，依次轮换拟合、校准和评价角色，配对攻击图跟随原图。拟合和阈值校准只使用正常图。每折阈值取校准分数升序第 ⌈0.95 × (样本数 + 1)⌉ 位，严格超过才报警。历史参照取自同口径的五视图对比页。未进行新攻击、自适应测试或独立数据集确认。</p>
<a href="metrics.csv">逐条件结果</a>　<a href="calibration.csv">每折阈值</a>　<a href="external.csv">新车误报</a>　<a href="matched.csv">配对检查</a>　<a href="archive.json">版本记录</a>　<a href="../20261224_五视图估计方法对比/检测结果对比.html">原五视图对照</a></details>
<script>
const metric=document.querySelector('#metric'),toggle=document.querySelector('#toggle');
function update(){
document.querySelectorAll('section').forEach(el=>el.hidden=el.id!==metric.value);
document.querySelector('#tip').textContent=({tpr:'阈值只用另一折正常图校准，目标误报 5%。八项平均为主要比较指标。',auc:'AUROC 衡量排序能力，0.5 接近随机。右侧误报率仍按预先校准的阈值计算。',tpr5:'在各评价集扫描阈值，取正常误报不超过 5% 时的最高检出率。仅作比较，不能当作上线效果。'})[metric.value];
}
metric.onchange=update;toggle.onclick=()=>{const on=document.body.classList.toggle('focus');toggle.setAttribute('aria-pressed',String(on));toggle.textContent=on?'显示全部方法':'只看主方法与五视图'};update();
</script></body></html>"""
checks = "".join(
    f'<tr><th>{LABELS[i].replace("<br>"," ")}</th><td>{r["success"]}</td>'
    f'<td>{r["pairs"]}</td><td>{r["larger"]}</td><td>{float(r["median"]):.4f}</td></tr>'
    for i, r in enumerate(rows("matched.csv"))
)
html = head + "".join(table(m) for m in ("tpr", "auc", "tpr5")) + tail + checks + foot
(DEST / "检测方法对比.html").write_text(html, "utf8")
for yaml_file in HERE.glob("*.yaml"):
    shutil.copyfile(yaml_file, DEST / yaml_file.name)
