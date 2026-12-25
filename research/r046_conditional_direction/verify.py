"""Reconstruct counts and projections independently from stored arrays. Audit only."""

from pathlib import Path
import json
import math
import shutil
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from capture import scores_for, final_roles, S, Q8, source
from study import (OUT, PRIOR, HERE, ROOT, MODELS, TAGS, P, checked, digest, inventory, read, read_pack,
                   require, subset, write)


def frame(key, root=OUT):
    return pd.read_csv(root / f"{key}.csv", encoding="utf-8", float_precision="round_trip")


def point(z):
    rank = math.ceil(.95 * (len(z) + 1))
    return sorted(z)[rank - 1]


def restore(x, key, level):
    if key in ("low_confidence", "low_margin"):
        logits = x["logits"].astype(float)
        if key == "low_confidence":
            return 1 - 1 / np.exp(logits - logits.max(1, keepdims=True)).sum(1)
        ranks = np.sort(logits, axis=1)
        return ranks[:, -2] - ranks[:, -1]
    if key == "standard":
        val = x["signed"].astype(float)**2
        val[x["grad"] <= S["grad_floor"]] = 0
        div = np.maximum(x["slope"].astype(float), S["slope_floor"]) * (level/255.0)**2
        np.testing.assert_allclose(val, x["proj"], rtol=1e-6, atol=1e-14)
        np.testing.assert_allclose(val/div, x[key], rtol=2e-6, atol=1e-12)
    return x[key].astype(float).mean(1)


def check_pilot():
    f = frame("paired", OUT / "probe")
    cols = ["denominator", "matched", "oracle", "oracle_perm", "oracle_phase", "visible",
            "visible_perm", "visible_phase", "ordinary_wrong"]
    pooled = f.groupby(["model", "rule", "control", "group"], as_index=False)[cols].sum()
    pooled.to_csv(OUT / "probe/pooled.csv", encoding="utf-8", index=False)
    total = 0
    for name in P["primary"]:
        for tag in TAGS:
            d = read_pack(OUT / "probe" / name / f"{tag}.npz")
            src = subset(name, tag)
            ids = src["fold"] == P["probe"]["fold"]
            require(np.array_equal(d["ids"], src["ids"][ids]), tag)
            require(np.array_equal(d["success"], src["success"][ids]), tag)
            for k in ("oracle", "visible", "visible_phase", "visible_perm"):
                require(d["cache_" + k].max() < 1.00001, "share > 1")
            for r in f[(f.model == name) & (f.tag == tag) & (f.group == "success")].itertuples():
                u, v = d["cache_rms"], d[r.control + "_rms"]
                m = d["success"] & (u > 0) & (v > 0) & (u <= v * 1.10) & (v <= u * 1.10)
                if r.rule == "rms_band":
                    m &= abs(d["cache_high"] - d[r.control + "_high"]) <= .05
                require(m.sum() == r.matched, (name, tag, r.control))
                for k in cols[2:-1]:
                    wins = (d["cache_" + k][m] > d[r.control + "_" + k][m]).sum()
                    require(wins == getattr(r, k), k)
                total += 1
    return total


def check_score_rows(x, key, level):
    original = x[key]
    raw = original.astype(float)
    if raw.ndim > 1:
        raw = raw.sum(1) / S["repeats"]
    np.testing.assert_allclose(restore(x, key, level), raw, rtol=1e-5, atol=2e-6)
    return raw


def check_model(name, level, counts):
    normal, ext, cal = (scores_for(name, tag) for tag in ("normal", "external", "cal17"))
    metrics = frame("metrics").query("model == @name")
    summary = frame("summary").query("model == @name").set_index("method")
    regular = frame("normal").query("model == @name").set_index(["method", "role"])
    cut = frame("thresholds").query("model == @name")
    q8 = frame("quantized").query("model == @name").set_index(["method", "tag"])
    rows, max_auc_error = 0, 0
    bad = {}
    for key in summary.index:
        z = check_score_rows(normal, key, level)
        ez = check_score_rows(ext, key, level)
        c = [point(z[normal["fold"] == j]) for j in [1, 2, 0]]
        cp = point(check_score_rows(cal, key, level))
        reported = cut[cut.method == key].sort_values("fold")
        np.testing.assert_allclose(reported.threshold, c, atol=1e-15, rtol=1e-12)
        np.testing.assert_allclose(reported.threshold17, cp, atol=1e-15, rtol=1e-12)
        line = np.take(c, normal["fold"])
        wrong = normal["pred"] != normal["label"]
        for group, f in (("normal", z > line), ("normal_wrong", (z > line)[wrong]),
                         ("external", ez > np.take(c, ext["fold"]))):
            row = regular.loc[(key, group)]
            require(int(f.sum()) == row.alarms and len(f) == row.n, (name, group, key))
        if not key.startswith("other_"):
            cells = metrics.loc[metrics.method == key]
            require(len(cells) == 8, key)
            require(abs(summary.loc[key, "eight"] - np.mean(cells.tpr.to_numpy())) < 1e-12, key)
    for tag in final_roles():
        a = scores_for(name, tag)
        slope = a["slope"]
        bad[tag] = dict(draws=slope.size, below_floor=int((slope <= S["slope_floor"]).sum()),
                        zero_gradient=int((a["grad"] <= S["grad_floor"]).sum()))
        check_score_rows(a, "standard", level)
        require(np.all(np.argmax(a["logits"], 1) == a["pred"]), tag)
        if tag not in TAGS:
            continue
        ids, success = a["ids"], a["success"]
        require(np.array_equal(subset(name, tag)["success"], success), "historic mask")
        require(int(success.sum()) == counts.loc[(name, tag), "pos"], "historic count")
        q = scores_for(name, Q8 + tag)
        joint = success & (q["pred"] != q["label"])
        for item in metrics[metrics.tag == tag].itertuples():
            key = item.method
            clean = check_score_rows(normal, key, level)
            s = check_score_rows(a, key, level)
            threshold = [point(clean[normal["fold"] == j]) for j in [1, 2, 0]]
            limit = np.take(threshold, normal["fold"][ids])
            hit = s > limit
            require((hit & success).sum() == item.alarms and hit.sum() == item.all_alarms, item)
            require(success.sum() == item.successful and len(s) == item.n, item)
            c = sorted(clean[ids], reverse=True)[math.floor(.05 * len(ids))]
            require(abs((s[success] > c).mean() - item.tpr_roc5) < 1e-12, item)
            y = np.r_[np.ones(success.sum()), np.zeros(len(s))]
            auc = roc_auc_score(y, np.r_[s[success], clean[ids]])
            max_auc_error = max(max_auc_error, abs(item.auroc - auc))
            if key in q:
                row = q8.loc[(key, tag)]
                flag = check_score_rows(q, key, level) > limit
                require(row.common == joint.sum() and flag[joint].sum() == row.common_alarms, row)
            rows += 1
    require(rows == len(metrics) and max_auc_error < 1e-10, name)
    return dict(cells=rows, max_auc_error=max_auc_error, numerical=bad)


def check_extra():
    summary = frame("summary")
    metrics = frame("metrics")
    intervals = frame("intervals")
    checks = 0
    for row in intervals.query("group == 'eight'").itertuples():
        table = metrics if row.model == "mean" else metrics[metrics.model == row.model]
        field = "tpr" if row.protocol == "fixed" else "tpr_roc5"
        m = table.groupby("method")[field].mean()
        require(abs(m["standard"] - m[row.reference] - row.difference) < 1e-12, row)
        checks += 1
    for r in summary[summary.model == "mean"].itertuples():
        if np.isfinite(r.eight):
            z = metrics.loc[metrics.method == r.method, "tpr"]
            require(len(z) == 32 and abs(r.eight - z.mean()) < 1e-12, r)
    for tag in ["transfer", "independent", "mechanism", "derivatives", "runtime_summary", "repeats"]:
        require(not frame(tag).empty, tag)
    require(len(frame("serial").serial.unique()) == 12, "serial count")
    require(len(frame("development")) == len(P["primary"]) * len(P["train"]["sigmas_255"]), "dev")
    return checks


def archive():
    counts = frame("denominators", PRIOR).set_index(["model", "attack"])
    sel = read(OUT / "selection.json")
    require(sel["capture"] == source(), "config or model code changed")
    for path, sha in sel["inputs"].items():
        checked(OUT / path, sha)
    total = int(counts.pos.sum())
    require(total == 67391, "denominators")
    parts = read(OUT / "data.json")["parts"]
    require(set(parts) == {"fit", "dev", "cal17", "normal"}, "source roles")
    for cfg in ["protocol.yaml", "followup.yaml"]:
        shutil.copyfile(HERE / cfg, OUT / cfg)
    for name in MODELS:
        cfg, binding = inventory(name)
        checked(ROOT / cfg["checkpoint"], binding["checkpoint_sha256"])
    checks = {name: check_model(name, sel["chosen"], counts) for name in MODELS}
    info = dict(common_success=total, models=checks, pair_checks=check_pilot(),
                interval_checks=check_extra(), torch=str(torch.__version__), python=sys.version,
                digest={str(p.relative_to(OUT)): digest(p) for p in sorted(OUT.rglob("*"))
                        if p.is_file() and p.suffix in (".json", ".csv", ".pt", ".npz", ".yaml")
                        and "interim" not in p.parts and p.name != "verification.json"},
                code={p.name: digest(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".yaml")})
    write(OUT / "verification.json", info)
    print("common successes", total, "verified cells", sum(m["cells"] for m in checks.values()),
          "paired checks", info["pair_checks"], "interval checks", info["interval_checks"])
    print("largest AUROC difference", max(m["max_auc_error"] for m in checks.values()))


if __name__ == "__main__":
    archive()
