"""Retrospective: small changes in logit magnitude can still swap the winner."""
import numpy as np
import pandas as pd
from base057 import TAGS, EVAL, check, digest, write
from report057 import REPORT, read_groups, save, summarize, summarize_families, selected
from intervals057 import weight_plan, method_series, describe, ALPHA

BRANCHES = ["occlude", "replace", "masked_replace", "mean_replace"]


def changes(raw):
    out = {}
    for tag, a in raw.items():
        extra = {"changes_" + k: np.sum(a["z_"+k].argmax(2) != a["pred"][:,None], axis=1)
                 for k in BRANCHES}
        out[tag] = {**a,**extra}
    return out


def detail(data, settings):
    rows = []
    t = settings.set_index("method").threshold
    for tag in ("normal", "external", *TAGS):
        a = data[tag]
        j = selected(a, tag)
        f = a["changes_replace"] > t["changes_replace"]
        low_margin = a["margin"] > t["margin"]
        for key in ["changes_mean_replace","changes_occlude","margin"]:
            b = a[key] > t[key]
            for part, cond in [("all",j), ("misclassified", j & (a["label"]!=a["pred"])),
                               ("beyond_margin", j & ~low_margin)]:
                if not cond.any():
                    continue
                rows.append(dict(tag=tag, group=part, control=key, n=cond.sum(),
                                 both=(cond&b&f).sum(), new=(cond&f&~b).sum(),
                                 lost=(cond&~f&b).sum(), neither=(cond&~f&~b).sum()))
    return rows


def main():
    data = changes(read_groups())
    methods = [*("changes_"+key for key in BRANCHES), "margin"]
    rows, calibration, stress = summarize(data, ALPHA, methods)
    stats = save("change_calibration", calibration)
    info = save("change_detail", rows)
    save("change_controls", stress)
    save("change_paired",detail(data,stats))
    summary = save("change_summary", summarize_families(info, stats))
    print(summary[summary.family=="eight"][
        ["method","threshold","cal_fp","fp","wrong_fp","external_fp","auc","tpr","scan_fp"]
    ].round(4).to_string(index=False))
    print(info[info.tag.isin(TAGS[-2:])][["method","tag","tp","n","auc","wrong_auc"]]
          .round(4).to_string(index=False))
    plan = weight_plan(data)
    v = method_series(data,"changes_replace",plan)
    rows = []
    for key in methods:
        b = method_series(data,key,plan)
        for metric in ("eight","cw","deepfool","normal","external"):
            rows.append(describe(key,"level",metric,b[metric]))
            if key!="changes_replace":
                rows.append(describe("changes_replace",key,metric,v[metric]-b[metric]))
    save("change_intervals", rows)
    write(REPORT/"change_audit.json", dict(script=digest(__file__), parent=digest(REPORT/"audit.json"),
          reports={p.name:digest(p) for p in REPORT.glob("change_*.csv")}))


if __name__ == "__main__":
    main()
