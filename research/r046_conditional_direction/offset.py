"""Post-hoc conditional-mean diagnostics. Do not change the primary score or its thresholds."""

import argparse
import numpy as np
import pandas as pd
import yaml

from capture import S, scores_for, Q8
from intervals046 import draws, interval, ratio
from metrics046 import mean, cutoff, score, thresholds, table
from study import P, MODELS, TAGS, HERE, OUT, read, require, manifest

PLAN = yaml.safe_load((HERE / "offset.yaml").read_text("utf-8"))
KEY = PLAN["conditional_label"]
CLASSES = manifest()["class_names"]
REFERENCE = CLASSES.index(PLAN["reference_class"])


def signed(a, raw=False):
    level = read(OUT / "selection.json")["chosen"]
    v = a["signed"].astype(float) * 255.0 / level
    v[a["grad"] <= S["grad_floor"]] = 0
    return v if raw else v / np.sqrt(np.maximum(a["slope"].astype(float), S["slope_floor"]))


def class_diagnostics(name, a, tag):
    # Only the group formed from the estimate is measurable given Y.
    standard = signed(a)
    _, scene = np.unique(a["scene"], return_inverse=True)
    weights = draws(a["scene"])
    out = []
    for i, label in enumerate(CLASSES):
        m = a[KEY] == i
        if not m.any():
            continue
        val = standard[m]
        count = np.bincount(scene, m.sum(1))
        sums = np.bincount(scene, (standard*m).sum(1))
        den = weights @ count.astype(float)
        numer = weights @ sums
        lo, hi = interval(numer[den > 0]/den[den > 0])
        out.append(dict(model=name, role=tag, estimate_class=label, n_draws=len(val),
                        n_chips=m.any(1).sum(), n_scenes=(count>0).sum(), mean=val.mean(), sd=val.std(),
                        positive=(val>0).mean(), low=lo, high=hi, second_moment=np.mean(val**2),
                        mean_share=val.mean()**2 / np.mean(val**2)))
    return out


def fit(a, fold, kind):
    raw = kind.startswith("raw")
    values = signed(a, raw)
    sel = a["fold"] == (fold+2) % 3
    means = np.zeros(len(CLASSES))
    if kind in ("raw", "original"):
        return means
    means[:] = values[sel].mean()
    if kind != "global":
        for j in range(len(means)):
            m = (a[KEY] == j) & sel[:, None]
            if m.any():
                means[j] = values[m].mean()
    return means


def adjusted(a, kind, centers):
    if kind in ("raw", "original"):
        return score(a, "proj" if kind == "raw" else "standard")
    diff = signed(a, kind.startswith("raw")) - centers[a[KEY]]
    return np.mean(diff**2, axis=1)


def evaluate_fold(a, packs, kind, name):
    flags = {k: np.zeros(len(x["ids"]), bool) for k, x in packs.items()}
    coefficients = []
    for f in range(3):
        train = a["fold"] == (f+2) % 3
        cal = a["fold"] == (f+1) % 3
        test = a["fold"] == f
        require(not np.any(train & cal | train & test | cal & test), "three-way split")
        center = fit(a, f, kind)
        threshold = cutoff(adjusted(a, kind, center)[cal])
        coefficients.append(dict(model=name, method=kind, fold=f, threshold=threshold,
                                 **dict(zip(CLASSES, center))))
        for key, x in packs.items():
            mask = x["fold"] == f
            flags[key][mask] = adjusted(x, kind, center)[mask] > threshold
    return flags, coefficients


def run(names, extended):
    detail, means, comparison, coefficients, inputs, ci = [], [], [], [], [], []
    for name in names:
        roles = ["normal", "external", *TAGS]
        if extended:
            roles += [*S["ordinary"], *(Q8 + tag for tag in TAGS)]
        packs = {k: scores_for(name, k) for k in roles}
        a = packs["normal"]
        for k in ["normal", "cal17", "external"]:
            means.extend(class_diagnostics(name, scores_for(name, k), k))
        by_kind = {}
        for kind in PLAN["methods"]:
            flags, coeff = evaluate_fold(a, packs, kind, name)
            by_kind[kind] = flags
            coefficients += coeff
            row = dict(model=name, method=kind)
            for role, x in packs.items():
                sel = x["success"] if role in TAGS else np.ones(len(x["label"]), bool)
                if role.startswith(Q8):
                    sel &= x["success"] & (x["pred"] != x["label"])
                hit = flags[role]
                if kind in ("original", "raw") and role in ["normal", "external", *TAGS]:
                    key = "standard" if kind == "original" else "proj"
                    require(np.array_equal(hit, score(x, key) > thresholds(a, key)[x["fold"]]), key)
                detail.append(dict(model=name, method=kind, role=role, n=sel.sum(),
                                   alarms=hit[sel].sum(), rate=mean(hit[sel])))
                row[role] = mean(hit[sel])
            row["eight"] = np.mean([row[t] for t in TAGS])
            row["normal_wrong"] = mean(flags["normal"][a["pred"] != a["label"]])
            per_class = []
            for j, label in enumerate(CLASSES):
                m = a["label"] == j
                flagged = flags["normal"] & m
                per_class.append(mean(flags["normal"][m]))
                inputs.append(dict(model=name, method=kind, label=label, n=m.sum(), alarms=flagged.sum(),
                                   correct_alarms=(flagged & (a["pred"] == a["label"])).sum(),
                                   fpr=per_class[-1], positive_all=(signed(a)[flagged] > 0).all(1).sum(),
                                   kept_pair=mean(a["same_pair"][m]), kept_top=mean(a["same_top"][m]),
                                   score=score(a, "standard")[m].mean()))
            row.update(worst_label=CLASSES[int(np.argmax(per_class))], max_fpr=max(per_class),
                       reference_fpr=per_class[REFERENCE])
            comparison.append(row)
        weights = draws(a["scene"])
        _, level = np.unique(a["scene"], return_inverse=True)
        for method, baseline in [("predicted", "original"), ("predicted", "raw_predicted"),
                                  ("global", "original"), ("raw_predicted", "raw")]:
            values, point = [], []
            for k in TAGS:
                d = by_kind[method][k].astype(float) - by_kind[baseline][k].astype(float)
                ok = packs[k]["success"]
                values.append(ratio(d[ok], level[packs[k]["ids"][ok]], weights))
                point.append(d[ok].mean())
            lo, hi = interval(np.mean(values, 0))
            ci.append(dict(model=name, method=method, baseline=baseline, diff=np.mean(point),
                           low=lo, high=hi))
    dest = OUT if extended and names == MODELS else OUT / "interim"
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in [("conditional_mean", means), ("offset_classes", inputs), ("offset_coefficients", coefficients),
                      ("offset_cells", detail), ("offset_intervals", ci)]:
        table(key, rows, dest)
    summary = table("offset_summary", comparison, dest)
    print(summary[["model", "method", "eight", "normal", "normal_wrong", "external",
                   "worst_label", "max_fpr"]].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    run(args.models, not args.main_only)
