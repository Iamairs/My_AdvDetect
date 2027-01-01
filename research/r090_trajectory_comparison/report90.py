"""将对比报告和原尺寸统计图打包为可离线阅读的单个 HTML。"""
from base64 import b64encode

import markdown

from compare90 import HERE, OUT


STYLE = """
body{margin:0;background:#f2f6f9;color:#193246;font:17px/1.88 "Microsoft YaHei",sans-serif}
article{max-width:1040px;margin:22px auto;padding:36px 6% 60px;background:white}
header{font-size:14px;color:#006e69;font-weight:bold;letter-spacing:1px}
h1{font-size:1.95em;line-height:1.4;margin:.45em 0 .7em}
h2{margin:2.1em 0 .65em;border-top:1px solid #cedde6;padding-top:1.25em;font-size:1.42em}
h3{font-size:1.19em;margin-top:1.6em}
p{margin:.8em 0}strong{color:#114c61}img{display:block;width:100%;height:auto}
nav{display:flex;flex-wrap:wrap;gap:.5em 1.4em;font-size:15px;margin-top:1.6em}
a{color:#085f78;text-decoration:underline;text-underline-offset:4px}
div{overflow-x:auto;margin:22px 0}table{width:100%;font-size:.88em;border-collapse:collapse;
font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:.48em .7em;border-bottom:1px solid #e0e9ef;text-align:right}
tr>:first-child{text-align:left}th{background:#1b3a53;color:white}
tr:nth-child(even){background:#f5f8fa}tbody tr:hover{background:#e4f2f3}
@media(max-width:720px){article{margin:0;padding:20px 5%}body{font-size:16px}h1{font-size:1.6em}}
@media print{body{font-size:10pt;background:white}article{margin:auto;padding:0}
nav{display:none}h2,h3{break-after:avoid}table,div,img{break-inside:avoid}
div{overflow:visible}table{font-size:8pt}td,th{padding:3px}th{color:#152e43}}
"""


def main():
    # 末行是项目内的相对链接，独立版保留正文并改用页内导航。
    md = (HERE / "结果.md").read_text(encoding="utf-8").strip().rsplit("\n\n", 1)[0]
    article = markdown.markdown(md, extensions=["tables"])
    image = OUT / "三种方法与同图对照.png"
    src = "../../" + OUT.parent.name + "/" + OUT.name + "/" + image.name
    if article.count(src) != 1:
        raise ValueError("报告中的图片路径和输出目录不一致")
    article = article.replace(src, "data:image/png;base64," + b64encode(image.read_bytes()).decode())
    article = article.replace("<table>", "<div><table>").replace("</table>", "</table></div>")
    parts = article.split("<h2>")
    labels = ["总览", "一　预测编码", "二　流匹配", "三　渐进压缩", "同图重采样", "迁移与泛化"]
    if len(parts) != len(labels) + 1:
        raise ValueError("请核查目录和小标题")
    nav = "".join(f'<a href="#s{i}">{s}</a>' for i, s in enumerate(labels))
    text = parts[0] + f"<nav>{nav}</nav>"
    text += "".join(f'<h2 id="s{i}">{s}' for i, s in enumerate(parts[1:]))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三种特征轨迹检测方法对比</title><style>{STYLE}</style>
<article><header>MSTAR　/　ResNet18　　2027 年 1 月 1 日</header>{text}</article></html>"""
    (OUT / "三种特征轨迹检测方法对比.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
