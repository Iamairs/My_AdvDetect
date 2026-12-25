"""Data binding and comparison tables for exploratory single-image diagnostics."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q = yaml.safe_load((HERE/"protocol.yaml").read_text("utf-8"))
SRC, OUT = ROOT/Q["source"], ROOT/Q["output"]
sys.path.insert(0, str(SRC))
from base048 import data, require, TAGS, P, inputs, blocks, classifier, arrays, tensor, to_numpy
from confirm048 import load_result, ROLES, Q as SETTINGS
from evaluate048 import cut, threshold_map, measure, benign, roc_auc

for k, sha in Q["source_sha256"].items():
    data.checked(SRC/k, sha)
require(P["pilot_fold"] == Q["reference_fold"] and
        Q["levels"] == [P["alpha"], SETTINGS["alpha_low"]], "protocol")
OUT.mkdir(exist_ok=True, parents=True)


def config(name):
    return yaml.safe_load((HERE/name).read_text("utf-8"))


def sources(*files):
    return {k:data.digest(HERE/k) for k in ("base049.py", "protocol.yaml", *files)}


def save(name, rows):
    a = pd.DataFrame(rows)
    a.to_csv(OUT/(name+".csv"), index=False, encoding="utf-8")
    return a


def pilot_part(a):
    use = a["fold"] == Q["reference_fold"]
    return {k:v[use] for k,v in a.items()}


def compare(items, keys, name):
    clean = items["normal"]
    ids = {v:k for k,v in enumerate(clean["ids"])}
    require(np.all(clean["fold"] == Q["reference_fold"]), "screen only")
    rows = []
    for tag in TAGS:
        a = items[tag]
        require(np.all(a["fold"] == Q["reference_fold"]), "screen only")
        i = np.array([ids[x] for x in a["ids"]])
        for k in keys:
            z, v = clean[k][i], a[k][a["success"]]
            rows.append(dict(tag=tag, method=k, n=len(z), success=len(v), auc=roc_auc(v,z),
                             tpr5=(v > cut(z,Q["levels"][0],False)).mean(),
                             tpr1=(v > cut(z,Q["levels"][1],False)).mean()))
    cells = save(name+"_cells", rows)
    stats = cells.groupby("method")[["auc","tpr5","tpr1"]].mean()
    detail = cells.pivot(index="method", columns="tag", values="tpr5")[TAGS]
    t = stats.join(detail).sort_values("tpr5", ascending=False)
    save(name,t.reset_index())
    return t


def evaluate(items, keys, name, protocol=None):
    if protocol is None:
        protocol = SETTINGS["protocols"]["confirm"]
    base = items["normal"]
    rows, controls, summary, cuts = [], [], [], []
    for key in keys:
        t, low = [threshold_map(base, key, protocol, p) for p in Q["levels"]]
        alt = cut(items["cal17"][key], P["alpha"])
        for f,g in protocol.items():
            u = base["fold"] == f
            cuts.append(dict(method=key, fold=f, calibration=g, threshold=t[f], strict=low[f],
                             n=u.sum(), fpr=(base[key][u] > t[f]).mean(), fpr1=(base[key][u] > low[f]).mean()))
        c = benign(items, key, protocol, t, low, alt)
        controls.extend(c)
        neg = {r["role"]:r for r in c}
        results = [measure(items, tag, key, protocol, t, low, alt) for tag in TAGS]
        rows.extend(results)
        fields = ["auroc", "tpr", "tpr1", "scan5", "scan1", "tpr17", "q8_fixed",
                  "q8_before", "q8_after", "q8_auc", "tpr_all", "auc_all"]
        mean = {k:np.mean([x[k] for x in results]) for k in fields}
        summary.append(dict(method=key, **mean, normal=neg["normal"]["fpr"],
                            normal1=neg["normal"]["fpr1"], wrong=neg["normal_wrong"]["fpr"],
                            external=neg["external"]["fpr"], cw=results[-2]["tpr"], df=results[-1]["tpr"]))
    save(name+"_cells", rows)
    save(name+"_thresholds", cuts)
    save(name+"_controls", controls)
    r = save(name+"_summary", summary).set_index("method")
    print((100*r[["auroc","tpr","normal","tpr1","normal1","scan5","scan1","cw","df","wrong","external"]])
          .round(2).to_string(), flush=True)
    return r
