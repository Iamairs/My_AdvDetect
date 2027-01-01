"""Create one self-contained report and export every locked score under its run ID."""
from base64 import b64encode
import csv
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re

import markdown
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = yaml.safe_load((HERE/"analysis.yaml").read_text(encoding="utf-8"))["runs"]
P = yaml.safe_load((HERE/"reader.yaml").read_text(encoding="utf-8"))
OUT = ROOT/RUNS["r091"]
DEST = OUT/"comparison"
NAME = "特征动态与对抗检测"
FIELDS = ["auroc", "tpr5", "fixed_tpr", "fixed_fpr", "external_fpr", "natural_fp", "n", "fp5"]


def require(test, item):
    if not test:
        raise ValueError(item)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def export():
    review = read(DEST/"review.json")["comparisons"]
    tables = {k: [] for k in ("summary", "metrics", "normal")}
    methods, data, keys = {}, {}, {}
    with (DEST/"error_strata.csv").open(encoding="utf-8-sig", newline="") as f:
        natural = {r["run"]+"/"+r["method"]: int(r["roc5_wrong_fp"]) for r in csv.DictReader(f)}
    for run, relative in RUNS.items():
        folder = ROOT/relative
        require(review[run]["registry"] == digest(folder/"evaluation.json"), run)
        methods[run] = read(folder/"lock.json")["methods"]
        for m in methods[run]:
            data[run+"/"+m] = {}
        for name, output in tables.items():
            with (folder/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            require(len(rows) == len(methods[run])*{"summary": 5, "metrics": 20, "normal": 6}[name],
                    (run, name, len(rows)))
            for r in rows:
                row = dict(run=run, **r)
                require(not output or list(output[0]) == list(row), "schema")
                output.append(row)
                key = run+"/"+r["method"]
                if name == "normal":
                    continue
                s = r["source"]
                panel = r.get("conditions", r.get("attack"))
                require(s in P["source"] and panel in P["panels"], (s, panel))
                keys.setdefault(s, set()).add(panel)
                values = [float(r[f]) for f in FIELDS]
                require(all(math.isfinite(t) and 0 <= t <= 1 for t in values[:5]), r)
                require(values[5] <= 27 and values[7] <= 40, r)
                stamp = s+"/"+panel
                require(stamp not in data[key], (key, stamp))
                data[key][stamp] = [round(z, 12) for z in values[:5]] + [int(z) for z in values[5:]]
                data[key][stamp].extend((round(float(r["vs_natural"]), 12), natural[key]))
    for name, rows in tables.items():
        with (DEST/(name+".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))
    index, use = [], set()
    for run, spec, title, kind in P["series"]:
        if kind == "static":
            members = spec.split("|")
            ticks = [P["labels"][m] for m in members]
        else:
            match = re.compile(re.escape(spec[:-1])+r"(\d+)$")
            members = sorted(m for m in methods[run] if match.fullmatch(m))
            ticks = [int(m.split("_")[-1]) for m in members]
            if kind == "block":
                ticks = ["入口" if i == 1 else "块 "+str(i-1) for i in ticks]
            else:
                ticks = ["初始" if i == 0 else str(i) for i in ticks]
        path = [run+"/"+m for m in members]
        require(len(path) > 1 and all(len(data[k]) == 25 for k in path), spec)
        use.update(path)
        index.append(dict(title=title, ticks=ticks, path=path, kind=kind))
    baseline = "r095/md_signed"
    require(baseline in use, baseline)
    use.update(run+"/md_signed" for run in RUNS)
    allowed = {s: [k for k in P["panels"] if k in choices] for s, choices in keys.items()}
    return dict(series=index, scores={k: data[k] for k in sorted(use)}, baseline=baseline,
                sources=P["source"], titles=P["panels"], allowed=allowed, fields=FIELDS+["vs_natural", "natural_fp5"])


def report():
    md = (HERE/"结果.md").read_text(encoding="utf-8").split("<!-- local -->")[0]
    # The local preprint's title is retained in the portable version.
    md, count = re.subn(r"\[JAD 预印本\]\(<\.\./\.\./[^>]+>\)",
                         "预印本《Detecting Adversarial Data via Provable Adversarial Noise Amplification》",
                         md)
    require(count == 1, "JAD citation")
    article = markdown.markdown(md, extensions=["tables"])
    def embed(match):
        path = (HERE/match[1]).resolve()
        require(path.parent == OUT and path.suffix == ".png", path)
        return 'src="data:image/png;base64,'+b64encode(path.read_bytes()).decode()+'"'
    article, count = re.subn(r'src="([^"]+\.png)"', embed, article)
    require(count == 3 and 'href="../' not in article, "local links")
    article = article.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    article = article.replace("<img ", '<img loading="lazy" ')
    sections = article.split("<h2>")
    titles = ["真实图对", "单图测量", "分攻击与迁移", "原方法改进", "其他尝试", "论文依据", "正常图预检", "评测口径"]
    require(len(sections) == len(titles)+1, "toc")
    nav = '<nav><a href="#viewer">交互曲线</a>'+''.join(
        f'<a href="#sec{i}">{escape(label)}</a>' for i, label in enumerate(titles))+"</nav>"
    body = "".join(f'<h2 id="sec{i}">{s}' for i, s in enumerate(sections[1:]))
    return sections[0]+nav, body


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data = export()
    lead, article = report()
    css = (HERE/"reader.css").read_text(encoding="utf-8")
    js = (HERE/"reader.js").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    require("</script" not in payload and "</script" not in js, "embedded script")
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>{NAME} · MSTAR / ResNet18</title><style>{css}</style></head>
<body><main><header id="start">MSTAR　 /　 ResNet18　　·　　2027 年 1 月 1 日　　·　　单折预检</header>
{lead}
<section id="viewer" aria-labelledby="caption">
<h2 id="caption">逐步查看检出率和误报</h2>
<p class="note">被测模型始终为 ResNet18。可切换攻击来源和条件，拖动滑块查看各步读数。汇总按攻击条件等权。</p>
<div class="controls">
<label>检测读数<select id="path"></select></label>
<label>攻击来源<select id="source"></select></label>
<label>评测条件<select id="condition"></select></label>
</div>
<p class="note" id="sample"></p>
<div id="legend"></div>
<div id="chart"></div>
<div class="slider"><span id="first"></span><input id="at" type="range" min="0" max="8" aria-label="查看某一步的结果"><span id="last"></span></div>
<div id="details" aria-live="polite"></div>
<div class="scroll" id="rows"></div>
<p class="note">TPR@5% 使用测试集 ROC 的误报限制。固定 TPR、固定 FPR、未见车误报和自然错分中的报警数都用 17° 校准线。虚线参照为末次 ReLU 前的单图马氏距离。自然错分对照把负例缩小到 27 张未受攻击却已分错类的图。</p>
<noscript>交互图需要启用 JavaScript，下面的正文、静态图和表格可直接阅读。</noscript>
</section>
{article}
<footer><a href="#start">回到开头</a>　·　<a href="#viewer">查看交互曲线</a></footer></main>
<script type="application/json" id="data">{payload}</script><script>{js}</script></body></html>"""
    dest = OUT/(NAME+".html")
    dest.write_text(html, encoding="utf-8")
    files = [dest, *(DEST/f for f in ("summary.csv", "metrics.csv", "normal.csv", "error_strata.csv"))]
    record = dict(outputs={x.name: digest(x) for x in files}, series=len(data["series"]),
                  points=len(data["scores"]), conditions=sum(len(t) for t in data["allowed"].values()))
    (DEST/"published.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(record)


if __name__ == "__main__":
    main()
