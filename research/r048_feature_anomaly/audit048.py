"""Independently recount alarms, ROC probabilities and changes in detected cases."""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from base048 import OUT, P, TAGS, table, data, require
from confirm048 import Q, METHODS, load_result


def check(items, name, protocol, keys=METHODS):
    raw = pd.read_csv(OUT/(name+"_cells.csv"), encoding="utf-8").set_index(["method","tag"])
    z = items["normal"]
    sel = np.isin(z["fold"], list(protocol))
    flags = {}
    for key in keys:
        def flag(a, level):
            r = np.zeros(len(a["pred"]), bool)
            for f, g in protocol.items():
                calibration = sorted(z[key][z["fold"] == g])
                q = calibration[math.ceil((1-level)*(1+len(calibration)))-1]
                use = a["fold"] == f
                r[use] = a[key][use] > q
            return r

        flags[key] = {"normal":flag(z, P["alpha"])[sel]}
        for tag in TAGS:
            a = items[tag]
            use = sel[a["ids"]]
            ok = use & a["success"]
            hit = flag(a, P["alpha"])[ok]
            flags[key][tag] = hit
            one = flag(a, Q["alpha_low"])[ok]
            v, b = a[key][ok], z[key][a["ids"][use]]
            y, score = np.r_[np.ones(len(v)), np.zeros(len(b))], np.r_[v, b]
            fp, tp, _ = roc_curve(y, score, drop_intermediate=False)
            u = raw.loc[key, tag]
            require(len(v) == u.success and len(b) == u.n, "recount denominators")
            require(hit.sum() == u.alarms and one.sum() == u.alarms1, "recount detections")
            np.testing.assert_allclose([roc_auc_score(y, score), tp[fp <= P["alpha"]].max(),
                                        tp[fp <= Q["alpha_low"]].max()],
                                       [u.auroc, u.scan5, u.scan1], rtol=1e-12)
    return flags


def delta(flags, name, pairs):
    changes = []
    for method, ref in pairs:
        for tag in ["normal", *TAGS]:
            a, b = flags[method][tag], flags[ref][tag]
            changes.append(dict(method=method, ref=ref, tag=tag, n=len(a), both=(a & b).sum(),
                                gained=(a & ~b).sum(), lost=(~a & b).sum(), neither=(~a & ~b).sum()))
    table(name+"_changes", changes)


if __name__ == "__main__":
    items = {t:load_result(t) for t in ["normal", *TAGS]}
    for name, protocol in Q["protocols"].items():
        flags = check(items, name, protocol)
        delta(flags, name, [("ordered","onehot_limit"), ("ordered","a_pos_pred"),
                            ("ordered","max_z_gap"), ("b_raw_pred","b_pos_pred")])
        print(name, "verified", len(METHODS)*len(TAGS), "rows")
