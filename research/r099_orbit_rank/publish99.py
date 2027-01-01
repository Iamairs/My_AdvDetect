"""Self-contained project report. All readings come from archived locked scores."""
from pathlib import Path
import csv
import json
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = yaml.safe_load((HERE/"reader.yaml").read_text(encoding="utf-8"))
RUNS = yaml.safe_load((HERE/"analysis.yaml").read_text(encoding="utf-8"))["runs"]
RUNS["cross"] = RUNS["r098"]+"/交叉消融"
RUNS["plain"] = RUNS["r099"]+"/无网络消融"
TARGET = ROOT/SPEC["output"]


def read_csv(run,table):
    with (ROOT/RUNS[run]/(table+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def create():
    TARGET.mkdir(exist_ok=True)
    methods = {run+"/"+key for rows in SPEC["tables"].values() for run,key,*_ in rows}
    methods.update(run+"/"+prefix+str(k) for run,prefix,_,steps in SPEC["paths"] for k in steps)
    values = {k:{} for k in sorted(methods)}
    export = []
    for run in RUNS:
        normal = {(v["method"],v["group"]):v for v in read_csv(run,"normal")}
        for tab in ("summary","metrics"):
            for row in read_csv(run,tab):
                key = run+"/"+row["method"]
                cond = row.get("attack") or row["conditions"]
                if key not in methods or cond not in SPEC["conditions"]:
                    continue
                name = row["source"]+"/"+cond
                res = [round(100*float(row[v]),5) for v in ("auroc","tpr5","fixed_tpr","fixed_fpr","external_fpr")]
                res.extend([int(row[v]) for v in ("natural_fp","n","fp5")])
                res.extend(round(100*float(normal[row["method"],k]["fixed_fpr"]),5)
                           for k in ("brightness","speckle","gaussian4","noise_8"))
                values[key][name] = res
                export.append([run,row["method"],row["source"],cond,*res])
    if any(len(v)!=24 for v in values.values()):
        raise ValueError({k:len(v) for k,v in values.items() if len(v)!=24})
    with (TARGET/"silent.csv").open(encoding="utf-8-sig",newline="") as f:
        silent = {r["source"]+"/"+r["conditions"]:[int(r["detected"]),int(r["both_quiet"])]
                  for r in csv.DictReader(f) if r["method"]=="scaled_3"}
    data = json.dumps({**SPEC,"values":values,"silent":silent},ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    content = (HERE/"reader.html").read_text(encoding="utf-8").replace("@@DATA@@",data)
    (TARGET/(SPEC["title"]+".html")).write_text(content,encoding="utf-8")
    with (TARGET/"检测指标.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out = csv.writer(f)
        out.writerow(["文件组","列名","来源","条件","AUROC%","TPR@5%","固定检出%","固定误报%","未见车误报%",
                      "自然错分中固定误报数","张次","ROC误报数","亮度误报%","散斑误报%","高斯误报%","均匀误报%"])
        out.writerows(export)
    print(len(methods),"methods",len(export),"rows",len(content),"characters")


if __name__ == "__main__":
    create()
