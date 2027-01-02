"""Compare every precomputed score. The held-out normal cutoff is never used for the fixed column."""
import csv
from scipy.stats import spearmanr
from base101 import P, DS, NAME, OUT, HERE, ROOT, np, check, save, digest, read, write
from audit101 import EVAL, ANALYSIS, TAGS, SOURCES, load
from report88 import measure, auc, changed, ratio, clean_row

METRICS = ("auc","tpr5","tpr","fpr","fpr5")
MODELS = {NAME:"ResNet18 直接","vgg19":"VGG19 迁移","mobilenet_v3_large":"MobileNetV3-Large 迁移"}
ATTACKS = dict(fgsm="FGSM",pgd="PGD",autoattack="AutoAttack",mean="三项等权")


def records(file):
    with file.open(encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))


def details(methods,fixed,roc,packs):
    audit = read(OUT/"audit.json")
    check(audit["evaluation"]==digest(EVAL) and audit["code"]==digest(HERE/"audit101.py"),"audit")
    for file,sha in audit["tables"].items():
        check(digest(OUT/file)==sha,file)
    expected = {(r["source"],r["condition"],r["method"]):r for r in records(OUT/"rank_check.csv")}
    clean,rows,macros = [],[],[]
    base = packs[NAME,"normal"]
    error = base["label"]!=base["views"][:,0]
    for j,m in enumerate(methods):
        clean.append(clean_row({"method":m},base,j,fixed[j],roc[j]))
        neg = base["values"][:,j]
        for src in SOURCES:
            group = []
            for tag in TAGS:
                p = packs[src,tag]
                scores = p["values"][:,j]
                switch = changed(p)
                hit,alarm = scores>roc[j],scores>fixed[j]
                row = dict(source=src,condition=tag,method=m,n=len(scores),
                           **measure(neg,scores,fixed[j],roc[j]),tp5=hit.sum(),tp=alarm.sum(),
                           switch=switch.sum(),tp5_switch=(hit&switch).sum(),tpr5_switch=ratio(hit,switch),
                           stable=(~switch).sum(),tp5_stable=(hit&~switch).sum(),tpr5_stable=ratio(hit,~switch),
                           auc_error=auc(neg[error],scores),auc_correct=auc(neg[~error],scores),
                           median=np.median(scores))
                ref = expected.pop((src,tag,m))
                for k in ("n","tp5","tp"):
                    check(int(ref[k])==row[k],k)
                np.testing.assert_allclose(row["auc"],float(ref["auc"]),rtol=0,atol=1.e-14)
                group.append(row)
            rows.extend(group)
            total = {k:sum(a[k] for a in group) for k in ("n","stable","switch")}
            rates = {k:np.mean([a[k] for a in group]) for k in
                     (*METRICS,"auc_error","auc_correct","tpr5_stable","tpr5_switch")}
            macros.append(dict(source=src,condition="mean",method=m,**total,**rates))
    check(not expected,"rank checks")
    return clean,rows,macros


def paired(methods,fixed,roc,packs):
    rows = []
    neg = packs[NAME,"normal"]["values"]
    for src in SOURCES:
        if src==NAME:
            continue
        for tag in TAGS:
            a,b = packs[NAME,tag],packs[src,tag]
            ids,i,k = np.intersect1d(a["ids"],b["ids"],return_indices=True,assume_unique=True)
            np.testing.assert_array_equal(a["label"][i],b["label"][k])
            for j,m in enumerate(methods):
                u,v = a["values"][i,j],b["values"][k,j]
                x,y = u>roc[j],v>roc[j]
                rows.append(dict(source=src,condition=tag,method=m,n=len(ids),auc_direct=auc(neg[:,j],u),
                            auc_transfer=auc(neg[:,j],v),tpr5_direct=x.mean(),tpr5_transfer=y.mean(),
                            direct_only=(x&~y).sum(),transfer_only=(y&~x).sum(),both=(x&y).sum(),
                            neither=(~x&~y).sum(),fixed_direct=(u>fixed[j]).mean(),fixed_transfer=(v>fixed[j]).mean()))
    return rows


def explanatory(methods,roc,packs):
    # The baseline comparison is descriptive. These hits are not combined into a detector.
    rows,events = [],[]
    for (src,tag),p in packs.items():
        val = p["values"]
        def score(m):
            return val[:,methods.index(m)]
        def alarm(m):
            return score(m)>roc[methods.index(m)]
        switch = changed(p)
        series = {"all":np.ones(len(val),bool),"stable":~switch,"switch":switch}
        if tag=="normal":
            series["error"] = p["views"][:,0]!=p["label"]
            series["correct"] = ~series["error"]
        for k,mask in series.items():
            part = dict(source=src,condition=tag,part=k,n=mask.sum())
            losses = p["curve_original"][mask]
            shares = losses/losses.sum(1,keepdims=True)
            for i,x in enumerate(np.median(shares,axis=0)):
                part["median_share_"+str(i+1)] = x
            for name in ("start","end"):
                part["rho_channel_"+name] = spearmanr(score(name)[mask],score("channel_mse")[mask])[0]
            for key,data in dict(speed=p["speed"],expected=p["dev_error"],spread=p["spread_transport"],
                 **{m:score(m) for m in ("flow","channel_mse","local_raw","local_transport","transport","end")}).items():
                part[key] = np.median(data[mask])
            for key in ("curve_original","curve_conditional"):
                for i,v in enumerate(np.median(p[key][mask],axis=0)):
                    part[key+"_"+str(i+1)] = v
            rows.append(part)
        for a,b in ANALYSIS["pairs"]:
            x,y = alarm(a),alarm(b)
            events.append(dict(source=src,condition=tag,first=a,second=b,n=len(val),
                         both=(x&y).sum(),first_only=(x&~y).sum(),second_only=(y&~x).sum(),
                         neither=(~x&~y).sum()))
    return rows,events


def common_mstar(macros):
    result,links = [],{}
    common = {k+"_8_255" for k in TAGS}
    for path,methods in ANALYSIS["mstar"].items():
        f = ROOT/"outputs"/path
        links[path] = digest(f)
        group = [v for v in records(f) if v["source"]==NAME and v["attack"] in common]
        for m in methods:
            a = [v for v in group if v["method"]==m]
            check(len(a)==3 and {v["attack"] for v in a}==common and
                  sum(int(v["n"]) for v in a)==2357,m)
            now, = [v for v in macros if v["source"]==NAME and v["method"]==m]
            row = dict(method=m,版本=ANALYSIS["titles"][m])
            for old,key in (("auroc","auc"),("tpr5","tpr5"),("fixed_tpr","tpr"),("fixed_fpr","fpr")):
                row["MSTAR_"+key] = np.mean([float(v[old]) for v in a])
                row["CIFAR10_"+key] = now[key]
            result.append(row)
    return result,links


def translated(clean,rows,macros,intervals):
    summary = []
    ci = {(r["source"],r["method"]):r for r in intervals if not r["subtract"] and r["metric"]=="tpr5"}
    index = {(r["source"],r["condition"],r["method"]):r for r in rows+macros}
    def pct(x):
        return "%.2f"%(float(x)*100)
    for src in SOURCES:
        for m,title in ANALYSIS["titles"].items():
            info, = [q for q in clean if q["method"]==m]
            for tag in ("mean",*TAGS):
                r = index[src,tag,m]
                bounds = ci[src,m]
                limits = "–".join(pct(bounds[col]) for col in ("low","high")) if tag=="mean" else ""
                summary.append({"样本来源":MODELS[src],"检测模型":"ResNet18","攻击条件":ATTACKS[tag],
                    "方法":title,"成功张次":r["n"],"AUROC (%)":pct(r["auc"]),"TPR@5% (%)":pct(r["tpr5"]),
                    "三项检出率95%区间 (%)":limits,"固定 TPR (%)":pct(r["tpr"]),"固定 FPR (%)":pct(r["fpr"]),
                    "固定误报数（2000张）":info["fp"],"其中自然错分（共89张）":info["fp_error"],
                    "始终未改判张次":r["stable"],"未改判组 TPR@5% (%)":pct(r["tpr5_stable"]),
                    "改判张次":r["switch"],"改判组 TPR@5% (%)":pct(r["tpr5_switch"]),
                    "固定阈值":info["threshold"],"测试ROC阈值":info["empirical"],"字段":m})
    return summary


def main():
    status = read(OUT/"intervals.json")
    check(status["evaluation"]==digest(EVAL) and status["analysis"]==digest(HERE/"分析.yaml")
          and status["code"]==digest(HERE/"intervals101.py") and status["table"]==digest(OUT/"intervals.csv"),
          "intervals")
    data = load()
    names,fixed,roc,packs = data
    clean,rows,macros = details(*data)
    intervals = records(OUT/"intervals.csv")
    lookup = {(r["source"],r["method"]):r for r in macros}
    for r in intervals:
        src,m,metric,other = (r[k] for k in ("source","method","metric","subtract"))
        v = lookup[src,m][metric]-(lookup[src,other][metric] if other else 0)
        np.testing.assert_allclose(v,float(r["value"]),rtol=0,atol=1.e-14)
    samples = paired(*data)
    feature,events = explanatory(names,roc,packs)
    comparison,links = common_mstar(macros)
    main_rows = translated(clean,rows,macros,intervals)
    files = dict(clean=clean,conditions=rows,summary=macros,paired=samples,descriptive=feature,
                 discordant=events,mstar=comparison,检测指标=main_rows)
    for name,table in files.items():
        save(OUT/(name+".csv"),table)
    write(OUT/"report.json",dict(code=digest(HERE/"report101.py"),evaluation=digest(EVAL),
          audit=digest(OUT/"audit.json"),intervals=digest(OUT/"intervals.json"),history=links,
          tables={k:digest(OUT/(k+".csv")) for k in files}))
    print("Verified",len(rows),"rank sums,",len(intervals),"interval estimates and contrasts")
    for m in ANALYSIS["titles"]:
        print(m,np.round(100*np.array([lookup[NAME,m][k] for k in METRICS[:4]]),2))


if __name__=="__main__":
    main()
