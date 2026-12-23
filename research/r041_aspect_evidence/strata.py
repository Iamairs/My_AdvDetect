"""Matched errors and operating points. Classification labels enter only this audit."""

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from common import HERE, OUT, DATA, MODELS, read_json, split, require, P
from evaluate import inputs, family, pct, auc
from decision import fold_array

RULE = yaml.safe_load((HERE / "response_structure.yaml").read_text("utf8"))
METHODS = [
    "original",
    "estimated",
    "view_late",
    "centered",
    "deep_and_output",
    "self_consensus",
    "self_plus_bank",
]
LABELS = read_json(DATA / "conversion_manifest.json")["class_names"]


def cdf(fit, q):
    data = np.sort(fit)
    # Linear interpolation avoids declaring most extremely small absolute gaps identical.
    points, index, counts = np.unique(data, return_index=True, return_counts=True)
    level = (index + counts / 2) / len(fit)
    return np.interp(q, points, level, left=0.0, right=1.0)


def match(u, raw, clean, candidates, scenes, ids, strict=()):
    # Maximum cardinality under the caliper, then nearest percentile; break ties in raw units.
    if not len(clean) or not len(candidates):
        return [], []
    delta = abs(u[clean, None] - u[candidates][None, :])
    rawdiff = abs(raw[clean, None] - raw[candidates][None, :])
    keep = (delta <= RULE["match"]["max_percentile"]) & (
        scenes[clean, None] != scenes[ids[candidates]][None, :]
    )
    for u2, raw2 in strict:
        x, y = raw2[clean, None], raw2[candidates][None, :]
        keep &= np.maximum(x, y) <= RULE["match"]["extra_max_ratio"] * np.minimum(x, y)
        gap = abs(u2[clean, None] - u2[candidates][None, :])
        keep &= gap <= RULE["match"]["max_percentile"]
        delta += gap + abs(x - y) / np.maximum(x + y, 1e-12)
    cost = np.where(keep, delta + 1e-10 * rawdiff / (1 + rawdiff), 2 * len(clean) + 1.0)
    rows, cols = linear_sum_assignment(cost)
    valid = keep[rows, cols]
    return clean[rows[valid]].tolist(), candidates[cols[valid]].tolist()


def compare(a, b):
    return 100 * ((b > a).mean() + 0.5 * (b == a).mean()) if len(a) else np.nan


def study(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    parts = split(ev["scene"])
    folds = fold_array(len(ok), parts)[ids]
    pred = info["order"][:, 0]
    n = len(ok)
    require(np.all(ids[:n] == np.arange(n)), "first block is normal")
    with np.load(OUT / f"{name}_self.npz") as a:
        values = {k: a[k] for k in METHODS}
        alerts = {k: a[k + "_flag"] for k in METHODS}
    cats = ev["label"]
    sections = RULE["group_angle"]
    ranges = (ev["az"] % 360 // sections).astype(int) * sections
    qmaps = {}
    for field in RULE["match"]["variables"]:
        raw = -s[field] if field == "margin" else s[field]
        u = np.zeros_like(raw)
        for f, te in enumerate(parts):
            idx = folds == f
            u[idx] = cdf(raw[parts[(f + 2) % 3]], raw[idx])
        qmaps[field] = (u, raw)
    matches = []
    summary = []
    roc = []
    groups = []
    for role, j in roles.items():
        if role == "normal":
            continue
        idx = ids[j]
        a = np.flatnonzero(success[j]) + j.start
        wrong = idx[~ok[idx]]
        for field in [*qmaps, "margin_strict", "original_strict", "both_strict"]:
            base = "original" if field == "both_strict" else field.removesuffix("_strict")
            u, raw = qmaps[base]
            strict = (
                list(qmaps.values())
                if field == "both_strict"
                else ([qmaps[base]] if field.endswith("_strict") else ())
            )
            all_i = []
            all_k = []
            for f in range(3):
                for c in np.unique(pred[wrong]):
                    w = wrong[(pred[wrong] == c) & (folds[wrong] == f)]
                    adv = a[(pred[a] == c) & (folds[a] == f)]
                    i, k = match(u, raw, w, adv, ev["scene"], ids, strict)
                    all_i += i
                    all_k += k
            ni, pi = np.asarray(all_i, int), np.asarray(all_k, int)
            require(len(np.unique(ni)) == len(ni) and len(np.unique(pi)) == len(pi), "one to one")
            require(np.all(pred[ni] == pred[pi]) and np.all(folds[ni] == folds[pi]), "conditioning")
            require(np.all(ev["scene"][ni] != ev["scene"][ids[pi]]), "distinct scenes")
            require(np.all(abs(u[ni] - u[pi]) <= RULE["match"]["max_percentile"]), "tolerance")
            for _, raw2 in strict:
                require(
                    np.all(
                        np.maximum(raw2[ni], raw2[pi])
                        <= RULE["match"]["extra_max_ratio"] * np.minimum(raw2[ni], raw2[pi])
                    ),
                    "5% raw score match",
                )
            for i, k in zip(ni, pi):
                matches.append(
                    dict(
                        model=name,
                        condition=role,
                        match=field,
                        clean=i,
                        adv=ids[k],
                        fold=folds[i],
                        pred=LABELS[pred[i]],
                        clean_value=raw[i],
                        adv_value=raw[k],
                        clean_margin=-s["margin"][i],
                        adv_margin=-s["margin"][k],
                        clean_bank=s["original"][i],
                        adv_bank=s["original"][k],
                        clean_percentile=u[i],
                        adv_percentile=u[k],
                        clean_score=values["self_consensus"][i],
                        adv_score=values["self_consensus"][k],
                        clean_alert=alerts["self_consensus"][i],
                        adv_alert=alerts["self_consensus"][k],
                    )
                )
            for key in METHODS:
                z = values[key]
                alarm = alerts[key]
                summary.append(
                    dict(
                        model=name,
                        condition=role,
                        group=family(role),
                        match=field,
                        method=key,
                        wrong=len(wrong),
                        success=len(a),
                        pairs=len(ni),
                        coverage=100 * len(ni) / len(wrong),
                        sufficient=len(ni) >= RULE["match"]["min_pairs"],
                        median_percentile_gap=np.median(abs(u[ni] - u[pi])) if len(ni) else np.nan,
                        med_diff=np.median(abs(raw[ni] - raw[pi])) if len(ni) else np.nan,
                        pair_win=compare(z[ni], z[pi]),
                        fp=alarm[ni].sum(),
                        tp=alarm[pi].sum(),
                        fpr=pct(alarm[ni]),
                        tpr=pct(alarm[pi]),
                        tpr_only=(~alarm[ni] & alarm[pi]).sum(),
                        fp_only=(alarm[ni] & ~alarm[pi]).sum(),
                    )
                )
        for key, z in values.items():
            neg = z[idx]
            pos = z[a]
            for alpha in RULE["coverage"]:
                k = len(neg) - int(np.floor(alpha * len(neg))) - 1
                t = np.partition(neg, k)[k]
                roc.append(
                    dict(
                        model=name,
                        condition=role,
                        group=family(role),
                        method=key,
                        alpha=alpha,
                        fpr=pct(neg > t),
                        tpr=pct(pos > t),
                        fpr_wrong=pct(z[wrong] > t),
                        n=len(neg),
                        pos=len(pos),
                        fp=(neg > t).sum(),
                        tp=(pos > t).sum(),
                    )
                )
        for split_name, keys in [
            ("true_class", cats[ids]),
            ("prediction", pred),
            ("angle", ranges[ids]),
        ]:
            for label in np.unique(keys[idx]):
                i = idx[keys[idx] == label]
                m = a[keys[a] == label]
                e = i[~ok[i]]
                for k, z in values.items():
                    alarm = alerts[k]
                    groups.append(
                        dict(
                            model=name,
                            condition=role,
                            group=family(role),
                            method=k,
                            field=split_name,
                            bin=LABELS[label] if split_name != "angle" else str(label),
                            n=len(i),
                            scenes=len(np.unique(ev["scene"][i])),
                            wrong=len(e),
                            fp=alarm[i].sum(),
                            fpr=pct(alarm[i]),
                            wrong_fp=alarm[e].sum(),
                            wrong_fpr=pct(alarm[e]),
                            pos=len(m),
                            tp=alarm[m].sum(),
                            tpr=pct(alarm[m]),
                            auc=auc(z[i], z[m]) if len(m) else np.nan,
                        )
                    )
    return matches, summary, roc, groups


if __name__ == "__main__":
    runs = [study(m) for m in MODELS]
    for key, blocks in zip(["matched_indices", "matched_errors", "low_fpr", "strata"], zip(*runs)):
        q = pd.DataFrame([row for block in blocks for row in block])
        q.to_csv(OUT / f"{key}.csv", index=False)
        if key == "matched_errors":
            g = q.groupby(["group", "match", "method"]).agg(
                wrong=("wrong", "sum"),
                pairs=("pairs", "sum"),
                fp=("fp", "sum"),
                tp=("tp", "sum"),
                cases=("sufficient", "sum"),
            )
            q["wins"] = q.pair_win * q.pairs / 100
            g["win_pct"] = 100 * q.groupby(["group", "match", "method"]).wins.sum() / g.pairs
            g["fp_pct"] = 100 * g.fp / g.pairs
            g["tp_pct"] = 100 * g.tp / g.pairs
            g.to_csv(OUT / "matched_summary.csv")
            print(
                g.loc[(slice(None), slice(None), ["original", "self_consensus"]), :]
                .round(2)
                .to_string()
            )
        if key == "low_fpr":
            q.groupby(["group", "alpha", "method"])[["fpr", "tpr", "fpr_wrong"]].mean().to_csv(
                OUT / "low_fpr_summary.csv"
            )
