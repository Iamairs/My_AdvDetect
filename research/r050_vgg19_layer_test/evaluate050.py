"""VGG19 summaries using r048's calibration, quantized inputs and benign controls."""
import numpy as np
import pandas as pd
from base050 import (Q, OUT, P, SETTINGS, ROLES, TAGS, KEYS, GROUPS, PROTOCOLS,
                     data, load, save, sources, require)
from evaluate048 import cut, threshold_map, measure, benign


def evaluate(items, name, protocol):
    clean = items["normal"]
    controls, cells, limits, by_fold, summary = [], [], [], [], []
    for k in KEYS:
        t = threshold_map(clean,k,protocol,P["alpha"])
        strict = threshold_map(clean,k,protocol,SETTINGS["alpha_low"])
        alt = cut(items["cal17"][k],P["alpha"])
        for f,g in protocol.items():
            i = clean["fold"] == f
            limits.append(dict(method=k,evaluation=f,calibration=g,n=(clean["fold"]==g).sum(),
                               test=i.sum(),threshold=t[f],threshold1=strict[f],threshold17=alt,
                               fpr=(clean[k][i]>t[f]).mean(),fpr1=(clean[k][i]>strict[f]).mean()))
            for tag in TAGS:
                a = items[tag]
                ok = (a["fold"] == f) & a["success"]
                by_fold.append(dict(method=k,tag=tag,fold=f,n=ok.sum(),alarms=(a[k][ok]>t[f]).sum(),
                                    tpr=(a[k][ok]>t[f]).mean(),tpr1=(a[k][ok]>strict[f]).mean()))
        neg = benign(items,k,protocol,t,strict,alt)
        controls.extend(neg)
        groups = {r["role"]:r for r in neg}
        rows = [measure(items,tag,k,protocol,t,strict,alt) for tag in TAGS]
        cells.extend(rows)
        expected = Q["confirm_success"] if name == "confirm" else Q["success"]
        require([v["success"] for v in rows] == expected,"success denominators")
        df = pd.DataFrame(rows).set_index("tag")
        stats = df[["auroc","tpr","tpr1","scan5","scan1","tpr_all","auc_all","tpr17",
                    "q8_fixed","q8_before","q8_after","q8_auc"]].mean().to_dict()
        first = GROUPS["linf"]
        summary.append(dict(method=k,**stats,tpr4=df.loc[first[:3],"tpr"].mean(),
                            tpr8=df.loc[first[3:],"tpr"].mean(),tpr6=df.loc[first,"tpr"].mean(),
                            cw=df.tpr.cw,deepfool=df.tpr.deepfool,normal=groups["normal"]["fpr"],
                            fp=groups["normal"]["alarms"],n=groups["normal"]["n"],
                            normal1=groups["normal"]["fpr1"],normal17=groups["normal"]["fpr17"],
                            correct=groups["normal_correct"]["fpr"],wrong=groups["normal_wrong"]["fpr"],
                            external=groups["external"]["fpr"]))
    save(name+"_thresholds",limits)
    save(name+"_cells",cells)
    save(name+"_folds",by_fold)
    save(name+"_controls",controls)
    r = save(name+"_summary",summary).set_index("method")
    cols = ["auroc","tpr","tpr4","tpr8","cw","deepfool","normal","scan5","tpr1","wrong","external","q8_fixed"]
    print(name,(100*r[cols]).round(2).to_string(),sep="\n",flush=True)


def run():
    items = {t:load(t) for t in ROLES}
    for name,protocol in PROTOCOLS.items():
        evaluate(items,name,protocol)
    data.write(OUT/"evaluation.json",dict(source=sources("evaluate050.py"),
               roles={t:data.digest(OUT/"scores"/(t+".npz")) for t in ROLES}))


if __name__ == "__main__":
    run()
