"""Independent order-statistic, AUROC and provenance checks. Save no data in the repository."""
import argparse
import math
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from common051 import P, Q, E, OUT, HERE, ROOT, data, require, selection, load_result, TAGS
from scores051 import read_scores, METHODS, score_file
from capture051 import path, load, coordinates
from ablate051 import K, C, with_controls


def read_csv(name):
    return pd.read_csv(OUT/(name+".csv"), encoding="utf-8")


def independent_threshold(s, alpha):
    return sorted(s)[math.ceil((1-alpha)*(len(s)+1))-1]


def verify_frame(items, prefix):
    rows = read_csv(prefix+"_cells")
    clean = items["normal"]
    cal = items["calibration"]
    summary = read_csv(prefix+"_summary").set_index("method")
    require(not set(cal["scene"]) & set(clean["scene"]), "scene overlap")
    require(len(rows) == len(TAGS)*len(summary), "number of metrics")
    for row in rows.itertuples():
        key, tag = row.method, row.tag
        a = items[tag]
        ok = a["success"].astype(bool)
        v, n, c = a[key][ok], clean[key], cal[key]
        p, q = (independent_threshold(c, alpha) for alpha in E["fpr"])
        s = summary.loc[key]
        require(len(v) == row.success and len(n) == row.n and (n>p).sum()==s.normal_hits, "count")
        require((v>p).sum()==row.alarms and (v>q).sum()==row.alarms1, (tag, key, "alarm count"))
        y = np.r_[np.ones(len(v)), np.zeros(len(n))]
        values = np.concatenate([v, n])
        fp, tp, _ = roc_curve(y, values, drop_intermediate=False)
        scan = [tp[fp <= alpha].max() for alpha in E["fpr"]]
        np.testing.assert_allclose([row.auc, row.tpr, row.tpr1, row.scan5, row.scan1, s.fpr, s.fpr1],
                                   [roc_auc_score(y, values), np.mean(v>p), np.mean(v>q),
                                    *scan, np.mean(n>p), np.mean(n>q)], rtol=1e-10, atol=1e-10)
    ref = rows.groupby("method")[["auc", "tpr", "tpr1", "scan5", "scan1"]].mean()
    np.testing.assert_allclose(ref, summary.loc[ref.index, ref.columns], rtol=1e-10, atol=1e-10)
    return len(rows)


def check_role(tag):
    role, ix = selection(tag)
    old = load_result(role)
    resp = load(tag, K)
    require(np.array_equal(resp["index"], ix) and np.array_equal(resp["coords"], coordinates(K)), tag)
    require(np.isfinite(resp["delta"]).all(), tag)
    a = read_scores(tag, K)
    for k in ("ids", "fold", "scene", "label", "success"):
        require(np.array_equal(a[k], old[k][ix]), (tag, k))
    require(np.array_equal(a["pred"], resp["z"].argmax(1)), tag+" pred")
    require(np.array_equal(a["historical_pred"], old["pred"][ix]), tag+" old")
    require(all(np.isfinite(a[m]).all() for m in METHODS), tag+" finite")
    info = data.read(path(tag, K).with_suffix(".json"))
    return dict(tag=tag, n=len(a["pred"]), prediction_changes=int((a["historical_pred"]!=a["pred"]).sum()),
                peak_C=info["peak_C"], seconds=info["seconds"], swaps=K*len(a["pred"]),
                images=info["images"], response=info["sha256"],
                scores={str(k):data.digest(score_file(tag, k)) for k in Q["counts"]})


def check_controls(items):
    cal = items["calibration"]
    pseudo_negative = read_csv("benign")
    for r in pseudo_negative.itertuples():
        a = items[r.tag]
        correct = a["label"]==a["pred"]
        mask = {"all":np.ones(len(correct), bool), "wrong":~correct, "correct":correct}[r.split]
        score = a[r.method][mask]
        t, q = (independent_threshold(cal[r.method], alpha) for alpha in E["fpr"])
        require(r.n == len(score) and r.alarms == (score>t).sum() and r.alarms1 == (score>q).sum(),
                (r.tag, r.method, r.split))
    quantized = read_csv("quantized")
    for r in quantized.itertuples():
        a, q, n = items[r.tag], items["q8_"+r.tag], items["normal"]
        ok = a["success"]
        v = ok & (a["pred"] != a["label"]) & (q["pred"] != q["label"]) & (n["pred"] == n["label"])
        t = independent_threshold(cal[r.method], E["fpr"][0])
        require(r.common == v.sum() and r.total == ok.sum(), (r.tag, r.method))
        np.testing.assert_allclose([r.common_after, r.fixed_after, r.common_before],
                                   [(q[r.method][v]>t).mean(), (q[r.method][ok]>t).mean(),
                                    (a[r.method][v]>t).mean()], atol=1e-12)
    return len(pseudo_negative)+len(quantized)


def verify_overlap(items):
    rows = read_csv("overlap")
    for r in rows.itertuples():
        a = items[r.tag]
        sel = a["success"] if r.tag in TAGS else slice(None)
        def alarm(m):
            base = items[r.basis][m]
            if r.basis == "normal":
                cutoff = sorted(base, reverse=True)[math.floor(len(base)*r.alpha)]
            else:
                cutoff = independent_threshold(base, r.alpha)
            return (a[m][sel] > cutoff).astype(int)
        out = np.bincount(alarm(E["primary"])*2+alarm(r.reference), minlength=4)
        require(out.sum()==r.n and out.tolist()==[r.neither,r.reference_only,r.primary_only,r.both],
                (r.tag,r.reference,r.alpha,r.basis))
    return len(rows)


def verify_sources(items, extras):
    bounds = read_csv("source_class_bounds").set_index("tag")
    tables = [read_csv("source_labels")]
    if extras:
        tables.append(read_csv("source_labels_q8"))
    checked = 0
    for tag, rows in pd.concat(tables).groupby("tag"):
        a = items[tag]
        pos = a["success"] & (a["pred"] != a["label"])
        second = a["runner"] == a["label"]
        masks = {"still_wrong":pos, "rank_3_or_lower":pos & ~second,
                 "high_confidence":pos & (a["confidence"] >= E["high_conf"])}
        for subset, group in rows.groupby("subset"):
            mask = masks[subset]
            require((group.n == mask.sum()).all(), (tag, subset))
            base = group.set_index("method").loc["runner_up"]
            require(base.source == (second & mask).sum(), (tag, subset, "second"))
            require((group.both <= group.source).all() and (group.source <= group.n).all(), tag)
            checked += len(group)
        if tag in TAGS:
            f = pd.DataFrame({k:a[k][pos] for k in ("pred", "runner", "label")})
            for group, col in [(["pred"], "prediction_only"), (["pred","runner"], "prediction_and_runner")]:
                count = f.groupby(group)["label"].value_counts().groupby(level=group).max().sum()
                require(count == bounds.loc[tag,col] and len(f) == bounds.loc[tag,"n"], (tag, col))
    return checked


def main(extras):
    roles = list(Q["priority"])
    if extras:
        roles += Q["controls"]+["q8_"+t for t in C["quantized"]]
    meta = [check_role(tag) for tag in roles]
    records = {}
    for k in Q["counts"]:
        items = {t:read_scores(t,k) for t in roles}
        records[str(k)] = verify_frame(items, "screen_"+str(k))
    records["ablation"] = verify_frame({t:with_controls(t) for t in Q["priority"]}, "mechanism")
    records["overlap"] = verify_overlap(items)
    records["source_rows"] = verify_sources(items, extras)
    if extras:
        records["controls"] = check_controls(items)
    split = read_csv("disjoint_summary")
    for row in split.itertuples():
        a = items[row.tag]
        selected = a["success"] if row.tag in TAGS else np.ones(len(a["ids"]), bool)
        exact = read_csv("mechanism/"+row.tag+"_edges").set_index("kind").loc[row.kind]
        require(selected.sum() == row.n == exact.n, "edge denominator")
        # Ties may select different maximum pairs in the two implementations.
        require(abs(round(row.full_both*row.n)-exact.both) <= exact.tied, "pair identity")
    out = "verification" if extras else "core_verification"
    files = {k.name: data.digest(k) for k in HERE.iterdir() if k.suffix in (".py", ".yaml")}
    generated = {k.relative_to(OUT).as_posix():data.digest(k) for k in OUT.rglob("*.csv")}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, encoding="utf-8").strip()
    data.write(OUT/(out+".json"), dict(base=P["base"], checked_from=revision, sources=files, roles=meta,
               csvs=generated, model=data.digest(OUT/"order_model.npz"), records=records,
               images=sum(x["n"] for x in meta), swaps=sum(x["swaps"] for x in meta)))
    print("checked", records, "swaps", sum(x["swaps"] for x in meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    main(args.controls)
