"""Out-of-fold calibration and common-denominator evaluation. All rates in [0, 1]."""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from capture import Q8, S, scores_for
from study import MODELS, P, OUT, TAGS, require

METHODS = ["standard", "proj", "gap_change", "noise_gap", "pixel", "grad", "phase_standard",
           "phase_proj", "low_margin", "low_confidence", "other_standard", "other_proj"]
GROUPS = {"eight": TAGS, "six": TAGS[:6], "4/255": TAGS[:3], "8/255": TAGS[3:6],
          "L2": TAGS[6:], "cross": S["cross_roles"]}


def table(name, rows, target=OUT):
    df = pd.DataFrame(rows)
    df.to_csv(target / (name + ".csv"), index=False, encoding="utf-8")
    return df


def mean(x):
    return float(x.mean()) if len(x) else np.nan


def score(a, key, draws=None):
    v = a[key].astype(float)
    return v if v.ndim == 1 else (v[:, draws] if draws is not None else v).mean(1)


def cutoff(values, conformal=True):
    n = len(values)
    if conformal:
        k = int(np.ceil((n + 1) * (1 - P["alpha"])))
    else:
        k = n - int(np.floor(P["alpha"] * n))
    require(0 < k <= n and np.isfinite(values).all(), "calibration")
    return np.partition(values, k-1)[k-1]


def thresholds(a, key, draws=None):
    z = score(a, key, draws)
    return np.array([cutoff(z[a["fold"] == (f + 1) % 3]) for f in range(3)])


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return np.nan
    # Probability of strict ordering plus half the probability of a tie.
    n = len(pos)
    ranks = rankdata(np.concatenate([pos, neg]))[:n]
    return (ranks.sum() - n*(n+1)/2) / (n * len(neg))


def matching(a, normal, use):
    # Closest misclassified normal in a different scene of the same evaluation fold.
    # A control may be reused. Neither scores nor alarms participate.
    diff = -a["low_margin"].astype(float)
    base = -normal["low_margin"].astype(float)
    ok = normal["pred"] != normal["label"]
    ix = np.flatnonzero(use)
    if not len(ix) or not ok.any():
        return ix[:0], ix[:0]
    ref = np.flatnonzero(ok)
    left, right = diff[ix, None], base[None, ref]
    ratio = np.maximum(left, right) / np.maximum(np.minimum(left, right), 1e-15)
    ratio[(a["fold"][ix, None] != normal["fold"][None, ref]) |
          (a["scene"][ix, None] == normal["scene"][None, ref])] = np.inf
    j = ratio.argmin(1)
    valid = ratio[np.arange(len(ix)), j] <= S["margin_match_ratio"]
    return ix[valid], ref[j[valid]]


def normal_groups(a, ext):
    ok = a["pred"] == a["label"]
    extra = np.isin(a["label"], np.unique(ext["label"]))
    return {"normal": np.ones(len(ok), bool), "normal_wrong": ~ok,
            "normal_correct": ok, "normal_two": extra, "normal_two_correct": extra & ok}


def normal_rates(name, a, b, cal, cut, table_rows, serial_rows):
    groups = normal_groups(a, b)
    good = b["pred"] == b["label"]
    for role, data, masks in (("soc", a, groups), ("external", b, {
            "external": np.ones(len(good), bool), "external_correct": good,
            "external_wrong": ~good})):
        for key in cut:
            value = score(data, key)
            flag = value > cut[key][data["fold"]]
            alt = value > cal[key]
            for label, mask in masks.items():
                table_rows.append(dict(model=name, method=key, role=label, n=int(mask.sum()),
                                       alarms=flag[mask].sum(), fpr=mean(flag[mask]),
                                       alarms17=alt[mask].sum(), fpr17=mean(alt[mask])))
            if role == "external":
                for serial in np.unique(data["serial"]):
                    m = data["serial"] == serial
                    serial_rows.append(dict(model=name, method=key, serial=serial, n=m.sum(),
                                            label=int(data["label"][m][0]), accuracy=good[m].mean(),
                                            alarms=flag[m].sum(), fpr=flag[m].mean(),
                                            n_correct=(good & m).sum(), fpr_correct=mean(flag[good & m])))


def attack_rows(name, a, x, role, cut, cal, matches, pairs):
    ids, y, success = x["ids"], x["label"], x["success"]
    ok = a["pred"][ids] == y
    wrong = x["pred"] != y
    require((~success | (ok & wrong)).all(), (name, role, "historic success"))
    failed = ok & ~wrong
    require(np.array_equal(a["fold"][ids], x["fold"]), "paired folds")
    i, j = matching(x, a, success)
    condition = x["same_pair"][:, 0]
    disjoint = x["disjoint"][:, 0]
    for key in cut:
        if key not in x:
            continue
        z, clean = score(x, key), score(a, key)
        negatives = clean[ids]
        roc = cutoff(negatives, False)
        pos = z[success]
        hit = z > cut[key][x["fold"]]
        base = clean > cut[key][a["fold"]]
        rec = dict(model=name, tag=role, method=key)
        matches.append(dict(**rec, denominator=success.sum(), n=len(i), unique_controls=len(set(j)),
                            tpr=mean(hit[i]), fpr_wrong=mean(base[j]),
                            above=mean(z[i] > clean[j]), tpr_minus_fpr=mean(hit[i]) - mean(base[j])))
        for subgroup, sel in (("same", condition), ("changed", ~condition), ("disjoint", disjoint)):
            m = success & sel
            pairs.append(dict(**rec, group=subgroup, n=m.sum(), alarms=hit[m].sum(), tpr=mean(hit[m])))
        yield dict(**rec, n=len(z), n_clean_ok=ok.sum(), successful=success.sum(),
                   alarms=hit[success].sum(), tpr=mean(hit[success]), all_alarms=hit.sum(),
                   tpr_all=mean(hit), tpr17=mean(pos > cal[key]), n_failed=failed.sum(),
                   tpr_failed=mean(hit[failed]), n_ambiguous=(ok & wrong & ~success).sum(),
                   tpr_roc5=mean(pos > roc), fpr_roc5=mean(negatives > roc),
                   roc_cutoff=roc, fpr=mean(base[ids]), fpr_paired=mean(base[ids][success]),
                   auroc=auc(pos, negatives), auroc_all=auc(z, negatives))


def quantized_rows(name, tag, x, q, normal, cut):
    ids = x["ids"]
    y = x["label"]
    original = x["success"]
    require(np.array_equal(ids, q["ids"]), tag)
    new = (normal["pred"][ids] == y) & (q["pred"] != y)
    common = original & new
    for key in cut:
        if key in q:
            regular = score(x, key) > cut[key][x["fold"]]
            quantized = score(q, key) > cut[key][q["fold"]]
            yield dict(model=name, tag=tag, method=key, n=len(ids), before=original.sum(), after=new.sum(),
                       common=common.sum(), common_alarms=quantized[common].sum(),
                       tpr_before=mean(regular[original]), tpr_after=mean(quantized[new]),
                       tpr_fixed=mean(quantized[original]), tpr_before_common=mean(regular[common]),
                       tpr_after_common=mean(quantized[common]),
                       flipped=mean(regular[common] != quantized[common]))


def summaries(metrics, fpr):
    rows = []
    for model, df in metrics.groupby("model", sort=False):
        for method, sub in df.groupby("method", sort=False):
            neg = fpr[(fpr.model == model) & (fpr.method == method)].set_index("role")
            row = dict(model=model, method=method, **neg.fpr.to_dict(), fpr17=neg.fpr17["normal"])
            for group, roles in GROUPS.items():
                g = sub[sub.tag.isin(roles)]
                if len(g) == len(roles):
                    row[group] = g.tpr.mean()
                    if group in ("eight", "cross"):
                        for metric in ["tpr_roc5", "tpr_all", "tpr17", "auroc"]:
                            row[metric + "_" + group] = g[metric].mean()
            rows.append(row)
    summary = pd.DataFrame(rows)
    average = summary.groupby("method", sort=False).mean(numeric_only=True).reset_index()
    average.insert(0, "model", "mean")
    return pd.concat([summary, average], ignore_index=True)


def evaluate(names, extended=True, target=OUT):
    results, clean, serial, limits, match, pairs, ordinary, quant = ([] for _ in range(8))
    for name in names:
        a, b, ref = [scores_for(name, tag) for tag in ("normal", "external", "cal17")]
        for fold in range(3):
            cal_scenes = set(a["scene"][a["fold"] == (fold+1) % 3])
            require(not cal_scenes & set(a["scene"][a["fold"] == fold]), "soc overlap")
            require(not cal_scenes & set(b["scene"][b["fold"] == fold]), "vehicle overlap")
        cut = {k: thresholds(a, k) for k in METHODS}
        alt = {k: cutoff(score(ref, k)) for k in METHODS}
        for k in cut:
            for f in range(3):
                limits.append(dict(model=name, method=k, fold=f, threshold=cut[k][f], threshold17=alt[k],
                                   n=(a["fold"] == (f+1)%3).sum(), n17=len(ref["ids"])))
        normal_rates(name, a, b, alt, cut, clean, serial)
        for tag in TAGS:
            x = scores_for(name, tag)
            results.extend(attack_rows(name, a, x, tag, cut, alt, match, pairs))
            if extended:
                q = scores_for(name, Q8 + tag)
                quant.extend(quantized_rows(name, tag, x, q, a, cut))
        if extended:
            for tag in S["ordinary"]:
                y = scores_for(name, tag)
                for key in cut:
                    if key not in y:
                        continue
                    changed = y["pred"] != a["pred"]
                    hit = score(y, key) > cut[key][y["fold"]]
                    ordinary.append(dict(model=name, tag=tag, method=key, n=len(hit), flipped=changed.sum(),
                                         alarms=hit.sum(), fpr=mean(hit), fpr_stable=mean(hit[~changed]),
                                         fpr_changed=mean(hit[changed])))
    target.mkdir(exist_ok=True, parents=True)
    metrics = table("metrics", results, target)
    negative = table("normal", clean, target)
    for key, rows in (("thresholds", limits), ("serial", serial), ("margin", match),
                      ("candidate", pairs), ("ordinary", ordinary), ("quantized", quant)):
        if rows:
            table(key, rows, target)
    df = table("summary", summaries(metrics, negative), target)
    print(df[df.model == "mean"][["method", "eight", "4/255", "8/255", "L2", "cross",
                                 "normal", "normal_wrong", "external"]].round(5).to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    partial = args.main_only or args.models != MODELS
    evaluate(args.models, not args.main_only, OUT / "interim" if partial else OUT)
