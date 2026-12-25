"""Separate scene-held thresholds, descriptive scans and benign controls."""
import numpy as np
from threadpoolctl import threadpool_limits

from base048 import OUT, P, TAGS, data, require, table, hashes
from confirm048 import Q, METHODS, SOURCE, ROLES, load_result
from pilot import roc_auc


def avg(x):
    return float(np.mean(x)) if len(x) else np.nan


def cut(x, alpha, calibrate=True):
    n = len(x)
    k = int(np.ceil((1-alpha)*(n+1))) if calibrate else n-int(np.floor(n*alpha))
    require(0 < k <= n and np.isfinite(x).all(), "threshold")
    return np.partition(x, k-1)[k-1]


def threshold_map(clean, m, protocol, alpha):
    t = np.full(len(Q["normal_counts"]), np.nan)
    for f, g in protocol.items():
        a, b = clean["fold"] == f, clean["fold"] == g
        require(not set(clean["scene"][a]) & set(clean["scene"][b]), "threshold leakage")
        t[f] = cut(clean[m][b], alpha)
    return t


def benign(items, m, protocol, t, low, alt):
    clean = items["normal"]
    rows = []
    for tag in ("normal", "external", *Q["extra_controls"]):
        a = items[tag]
        correct = a["pred"] == a["label"]
        valid = np.isin(a["fold"], list(protocol))
        for f, g in protocol.items():
            require(not set(a["scene"][a["fold"] == f]) &
                    set(clean["scene"][clean["fold"] == g]), "scene leakage")
        masks = {tag: valid, tag+"_correct": valid & correct, tag+"_wrong": valid & ~correct}
        alarm = a[m] > t[a["fold"]]
        strict = a[m] > low[a["fold"]]
        for key, s in masks.items():
            rows.append(dict(method=m, role=key, n=s.sum(), alarms=alarm[s].sum(),
                             fpr=avg(alarm[s]), alarms1=strict[s].sum(), fpr1=avg(strict[s]),
                             fpr17=avg(a[m][s] > alt)))
    return rows


def measure(items, tag, m, protocol, t, low, alt):
    clean, a, q = items["normal"], items[tag], items["q8_"+tag]
    ids = a["ids"]
    valid = np.isin(a["fold"], list(protocol))
    ok = a["success"] & valid
    high = ok & (1-a["msp"] >= P["high_conf"])
    require(np.array_equal(q["ids"], ids) and np.array_equal(a["fold"], clean["fold"][ids]), tag)
    require(np.array_equal(clean["label"][ids], a["label"]), tag+" labels")
    initial = clean["pred"][ids] == a["label"]
    require((~ok | (initial & (a["pred"] != a["label"]))).all(), tag+" success")
    survives = ok & (q["pred"] != a["label"])
    v, neg = a[m], clean[m][ids[valid]]
    flag, flag1 = v > t[a["fold"]], v > low[a["fold"]]
    alarmq = q[m] > t[q["fold"]]
    false = neg > t[a["fold"][valid]]
    false1 = neg > low[a["fold"][valid]]
    scan5 = cut(neg, P["alpha"], False)
    scan1 = cut(neg, Q["alpha_low"], False)
    return dict(method=m, tag=tag, n=len(neg), success=ok.sum(), auroc=roc_auc(v[ok], neg),
                alarms=flag[ok].sum(), tpr=avg(flag[ok]), fpr=avg(false), false=false.sum(),
                alarms1=flag1[ok].sum(), tpr1=avg(flag1[ok]), fpr1=avg(false1),
                scan5=avg(v[ok] > scan5), scan1=avg(v[ok] > scan1),
                scan_fpr5=avg(neg > scan5), scan_fpr1=avg(neg > scan1),
                n_high=high.sum(), hits_high=flag[high].sum(), tpr_high=avg(flag[high]),
                changed=avg(v[ok] > clean[m][ids[ok]]), tpr_all=avg(flag[valid]),
                auc_all=roc_auc(v[valid], neg), tpr17=avg(v[ok] > alt),
                survived=survives.sum(), q8_before=avg(flag[survives]), q8_after=avg(alarmq[survives]),
                q8_fixed=avg(alarmq[ok]), q8_auc=roc_auc(q[m][ok], neg))

def evaluate(items, prefix, protocol, methods=METHODS):
    clean = items["normal"]
    rows, controls, thresholds, folds = [], [], [], []
    summary = []
    for m in methods:
        t = threshold_map(clean, m, protocol, P["alpha"])
        low = threshold_map(clean, m, protocol, Q["alpha_low"])
        alt = cut(items["cal17"][m], P["alpha"])
        for f, g in protocol.items():
            test = clean["fold"] == f
            thresholds.append(dict(method=m, evaluation=f, calibration=g, n=(clean["fold"] == g).sum(),
                                   test=test.sum(), threshold=t[f], threshold1=low[f], threshold17=alt,
                                   fpr=avg(clean[m][test] > t[f]), fpr1=avg(clean[m][test] > low[f])))
            for tag in TAGS:
                a = items[tag]
                idx = (a["fold"] == f) & a["success"]
                folds.append(dict(method=m, tag=tag, fold=f, success=idx.sum(),
                                  alarms=(a[m][idx] > t[f]).sum(), tpr=avg(a[m][idx] > t[f]),
                                  tpr1=avg(a[m][idx] > low[f])))
        neg = benign(items, m, protocol, t, low, alt)
        controls.extend(neg)
        groups = {s["role"]: s for s in neg}
        cells = [measure(items, tag, m, protocol, t, low, alt) for tag in TAGS]
        rows.extend(cells)
        stats = {key: avg([s[key] for s in cells]) for key in (
            "auroc", "tpr", "tpr1", "scan5", "scan1", "tpr_all", "auc_all",
            "tpr17", "q8_fixed", "q8_before", "q8_after", "q8_auc")}
        summary.append(dict(method=m, **stats, normal=groups["normal"]["fpr"],
                            normal1=groups["normal"]["fpr1"], normal17=groups["normal"]["fpr17"],
                            correct=groups["normal_correct"]["fpr"], wrong=groups["normal_wrong"]["fpr"],
                            external=groups["external"]["fpr"], cw=cells[-2]["tpr"], df=cells[-1]["tpr"]))
    table(prefix+"_thresholds", thresholds)
    table(prefix+"_cells", rows)
    table(prefix+"_controls", controls)
    table(prefix+"_folds", folds)
    s = table(prefix+"_summary", summary).set_index("method")
    print(prefix, "successful", sum(x["success"] for x in cells), flush=True)
    cols = ["auroc", "tpr", "normal", "tpr1", "normal1", "scan5", "scan1",
            "cw", "df", "wrong", "external", "q8_fixed"]
    print((100*s[cols]).round(2).to_string(), flush=True)
    return s


def run():
    items = {tag: load_result(tag) for tag in ROLES}
    for name, protocol in Q["protocols"].items():
        evaluate(items, name, protocol)
    data.write(OUT/"confirmation.json", dict(source=dict(SOURCE, **hashes("evaluate048.py")),
                                             hashes={k:data.digest(OUT/"confirm"/(k+".npz")) for k in ROLES}))


if __name__ == "__main__":
    with threadpool_limits(Q["work_threads"]):
        run()
