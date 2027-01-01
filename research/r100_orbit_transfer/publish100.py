"""Build a portable view of the audited results. No weights or per-image records in the HTML."""
import csv
import hashlib
import json
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = HERE.parents[1]/P["output"]/"对比"
DATA = {"mstar":"MSTAR","cifar10":"CIFAR-10"}
NAMES = {"resnet18":"ResNet18","vgg19":"VGG19","mobilenet_v1":"MobileNetV1",
         "mobilenet_v3_large":"MobileNetV3-Large","vit_tiny_patch16":"ViT-Tiny"}
KEYS = {"scaled_3":"标准化 · 3","flow_3":"可逆网络 · 3","scaled_21":"标准化 · 21","flow_21":"可逆网络 · 21",
        "ordinary_md":"原图马氏距离","low_margin":"原图分类分差","r088":"r088 同图重采样",
        "scaled_held_3":"标准化 · 3，不校正类别","flow_held_3":"可逆网络 · 3，不校正类别",
        "scaled_held_21":"标准化 · 21，不校正类别","flow_held_21":"可逆网络 · 21，不校正类别",
        "scaled_one":"标准化 · 仅正向","flow_one":"可逆网络 · 仅正向",
        "scaled_switch_3":"标准化 · 3，改判比例","flow_switch_3":"可逆网络 · 3，改判比例",
        "scaled_switch_21":"标准化 · 21，改判比例","flow_switch_21":"可逆网络 · 21，改判比例"}
TAGS = {"three":"8/255 三项平均","six":"4/255 与 8/255 六项平均","eight":"直接八项平均",
        "cw":"CW","deepfool":"DeepFool"}
for attack,title in (("fgsm","FGSM"),("pgd","PGD"),("autoattack","AutoAttack")):
    TAGS[attack] = title+" 8/255"
    for size in (4,8):
        TAGS[f"{attack}_{size}_255"] = f"{title} {size}/255"
RATES = ("auc","tpr5","fpr5","tpr","fpr")
COUNTS = ("n","tp5","tp","stable","stable_tp5","quiet","quiet_tp5","normal_quiet","normal_quiet_fp5")
TITLE = "局部细节旋转的跨模型检测结果"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(k):
    with (OUT/(k+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def number(v):
    return None if v=="" or v is None else float(v)


def percent(v):
    return None if number(v) is None else round(100*float(v),8)


def count(v):
    return None if number(v) is None else int(v)


def as_json(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))


def check_files():
    audit = as_json("audit")
    report = as_json("report")
    checks = {**audit["files"],**{k+".csv":v for k,v in report["tables"].items()},
              **{k+".csv":as_json(k)["sha"] for k in ("direct_intervals","transfer_intervals")},
              "three.csv":as_json("three")["verified"]}
    verify = as_json("three")
    if verify["code"]!=digest(HERE/"three100.py") or audit["code"]!=digest(HERE/"audit100.py"):
        raise ValueError("verification code changed")
    if verify["traced"]:
        checks["batch_differences.csv"] = verify["trace"]
    for key,value in checks.items():
        if digest(OUT/key)!=value:
            raise ValueError(key)
    if as_json("three")["frozen"]!=report["stamp"]["frozen"]:
        raise ValueError("three-view verification")
    return checks


def collect():
    clean = {(r["dataset"],r["target"],r["method"],r["sample"]):r for r in load("clean")}
    ci = {(r["dataset"],r["target"],r["method"],r["panel"]):[percent(r["low"]),percent(r["high"])]
          for r in load("direct_intervals") if r["minus"]=="" and r["metric"]=="tpr5"}
    paths,export = {},[]
    for r in load("summary")+load("conditions"):
        d,t,s,m = [r[k] for k in ("dataset","target","source","method")]
        c = r.get("panel") or r["condition"]
        fixed = clean[d,t,m,"normal"]
        ext = clean.get((d,t,m,"external"))
        v = {k:percent(r[k]) for k in RATES}
        v.update({k:count(r[k]) for k in COUNTS})
        v.update(external=percent(ext["fpr"]) if ext else None,errors=int(fixed["errors"]),
                 error_fp=int(fixed["error_fp"]),fp=int(fixed["fp"]),neg=int(fixed["n"]),
                 ci=ci.get((d,t,m,c)) if s==t else None)
        paths.setdefault("/".join([d,t,s]),{}).setdefault(c,{})[m] = v
        export.append([DATA[d],NAMES[t],NAMES[s],TAGS[c],KEYS[m],v["n"],
               *(v[k] for k in RATES),v["external"],v["fp"],v["neg"],v["error_fp"],v["errors"],
               v["stable_tp5"],v["stable"],v["quiet_tp5"],v["quiet"],v["normal_quiet_fp5"],v["normal_quiet"]])
    return paths,export


def reader(paths,export):
    result = dict(data=DATA,names=NAMES,models=P["targets"],methods=KEYS,conditions=TAGS,paths=paths)
    data = json.dumps(result,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    template = (HERE/"reader.html").read_text(encoding="utf-8")
    (OUT/(TITLE+".html")).write_text(template.replace("@@RESULT@@",data),encoding="utf-8")
    with (OUT/"检测指标.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["数据集","接收模型","样本来源","条件","方法","成功张次","AUROC%","TPR@5%","ROC实际误报%",
            "固定检出%","固定误报%","未见车固定误报%","正常误报","正常图数","错分中误报","自然错分",
            "未改判中检出@5%","未改判张次","两项原图指标均未报时检出@5%","两项均未报张次",
            "正常两项均未报中误报@5%","正常两项均未报张数"])
        writer.writerows(export)

def draw(paths):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import FancyBboxPatch
    ink,muted,line = "#152E45","#506778","#DEE6EB"
    teal,amber = "#007269","#AB5507"
    font = next(n for n in ("Microsoft YaHei","Noto Sans CJK SC","SimHei")
                if n in {f.name for f in font_manager.fontManager.ttflist})
    mpl.rcParams.update({"font.family":font,"text.color":ink,"xtick.color":muted,"axes.unicode_minus":False})
    fig = plt.figure(figsize=(15.5,12.2),facecolor="white")
    def text(x,y,s,size=11,color=ink,bold=False,ha="left"):
        fig.text(x,y,s,color=color,size=size,weight="bold" if bold else "normal",ha=ha,va="center")
    text(.045,.949,"同一张图的局部细节改变后，哪些分类器能显出异常？",21,bold=True)
    text(.045,.902,"三位置检测    /    原图和正反两端    /    FGSM、PGD、AutoAttack 各占三分之一，扰动上限均为 8/255",12,muted)
    text(.045,.846,"直接攻击",14,bold=True)
    text(.258,.846,"TPR@5%",12,bold=True)
    text(.333,.846,"●  可逆网络",11,teal,True)
    text(.416,.846,"◆  标准化",11,amber)
    text(.575,.846,"标准化",11,amber,True,"center")
    text(.657,.846,"可逆网络",11,teal,True,"center")
    text(.739,.846,"AUROC",11,ink,True,"center")
    text(.829,.846,"固定误报",11,ink,True,"center")
    text(.918,.846,"未见车误报",11,ink,True,"center")
    for x,s in ((.045,"数据集"),(.118,"接收模型"),(.575,"TPR@5%"),(.657,"TPR@5%"),
                (.739,"可逆网络"),(.829,"可逆网络"),(.918,"可逆网络")):
        text(x,.815,s,10,muted,ha="left" if x<.23 else "center")
    ax = fig.add_axes([.258,.481,.255,.318])
    ax.set_xlim(0,100)
    ax.set_ylim(7.2,-.56)
    ax.grid(axis="x",color=line,lw=.7)
    ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    ax.tick_params(length=0,pad=4,labelsize=9)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    models = [(d,m) for d in DATA for m in P["targets"][d]]
    for i,(ds,m) in enumerate(models):
        yy = i+.53*(i>=4)
        fy = .481+.318*(7.2-yy)/7.76
        if i in (0,4):
            text(.045,fy,DATA[ds],11,ink,True)
        text(.118,fy,NAMES[m],10.3)
        h = paths.get("/".join((ds,m,m)),{}).get("three",{})
        if not h:
            continue
        a,b = h["scaled_3"],h["flow_3"]
        t,s = b["tpr5"],a["tpr5"]
        if b["ci"]:
            ax.plot(b["ci"],[yy+.08]*2,color=teal,lw=2.8,alpha=.52,solid_capstyle="round")
        ax.scatter(t,yy+.08,s=71,color=teal,edgecolor="white",linewidth=.8,clip_on=False,zorder=3)
        ax.scatter(s,yy-.11,s=36,color=amber,marker="D",edgecolor="white",linewidth=.65,clip_on=False,zorder=3)
        for x,n,c in ((.575,s,amber),(.657,t,teal),(.739,b["auc"],ink),(.829,b["fpr"],ink),(.918,b["external"],ink)):
            text(x,fy,"—" if n is None else f"{n:.2f}%",11,c,x==.657,"center")
    fig.add_artist(mpl.lines.Line2D([.045,.955],[.623,.623],transform=fig.transFigure,color=line,lw=.9))
    text(.045,.427,"横线给出网络版检出率的 95% 重抽区间。TPR@5% 使用测试正常图的误报上限，固定误报使用预先校准的阈值。",10.8,muted)
    text(.045,.370,"同一台接收模型，换一种样本来源",14,bold=True)
    text(.357,.370,"可逆网络三位置  ·  TPR@5%     /     横向读每一行，方框标出直接攻击",11,muted)
    short = dict(NAMES,mobilenet_v3_large="MobileNetV3-L")
    scale = mpl.colors.LinearSegmentedColormap.from_list("ocean",["#F0F5F6","#99D6CD","#055B57"])
    for d,x in (("mstar",.045),("cifar10",.545)):
        names = P["targets"][d]
        size = .093 if d=="mstar" else .1
        text(x,.323,DATA[d],11,bold=True)
        for col,s in enumerate(names):
            cx = x+.105+(col+.5)*size
            text(cx,.323,short[s],9.8,muted,ha="center")
        for row,t in enumerate(names):
            y = .287-row*.057
            text(x,y,short[t],9.9)
            for col,s in enumerate(names):
                entry = paths.get("/".join((d,t,s)),{}).get("three",{}).get("flow_3")
                if not entry:
                    continue
                v,n = entry["tpr5"],entry["n"]
                same = t==s
                cx = x+.105+(col+.5)*size
                bg = "#EEF2F5" if v is None else scale(v/100.)
                fg = ink if v is None or v<78 else "white"
                box = FancyBboxPatch((cx-size/2+.002,y-.025),size-.004,.050,
                    boxstyle="round,pad=0.001,rounding_size=0.004",linewidth=1.6 if same else 0,
                    facecolor=bg,edgecolor=ink,transform=fig.transFigure,zorder=1)
                fig.add_artist(box)
                text(cx,y+.007,"—" if v is None else f"{v:.2f}%",10.7,fg,True,"center")
                text(cx,y-.012,f"{n:,} 张次",8.5,fg,ha="center")
    bar = fig.add_axes([.704,.108,.190,.016])
    bar.imshow([list(range(101))],aspect='auto',cmap=scale,extent=(0,100,0,1))
    bar.set_yticks([])
    bar.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    bar.tick_params(length=0,pad=4,labelsize=9)
    bar.spines[:].set_visible(False)
    text(.545,.116,"检出率",10,muted)
    text(.045,.055,"表内行是接收模型，列是样本来源。迁移只统计原图都判对、受扰图都判错的记录。各格分母不同，无法直接当成配对差值。",10.7,muted)
    text(.045,.027,"MSTAR 第 2 折普通图 818 张，未见车辆 1,013 张。CIFAR-10 每个模型使用相同的 2,000 张正常测试图。各接收模型分别校准。",10.3,muted)
    for suf,dpi in (("",172),("_预览",89)):
        fig.savefig(OUT/(TITLE+suf+".png"),dpi=dpi,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    inputs = check_files()
    paths,export = collect()
    if len(paths)!=sum(len(v)**2 for v in P["targets"].values()):
        raise ValueError("missing model pairs")
    reader(paths,export)
    draw(paths)
    files = [TITLE+suffix for suffix in (".html",".png","_预览.png")]+["检测指标.csv"]
    info = dict(files={f:digest(OUT/f) for f in files},inputs=inputs,rows=len(export),
                code={s:digest(HERE/s) for s in ("reader.html","publish100.py")})
    (OUT/"viewer.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(len(paths),"pairs",len(export),"rows",OUT)
