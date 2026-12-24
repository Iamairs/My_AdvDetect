"""只解释已保存的分数。配对、固定原预测类和分支归因均不改变主表判决。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from settings import (
    DEST,
    LEVELS,
    MODELS,
    OPT,
    OUT,
    PLAN,
    TAGS,
    bound_pack,
    ext_records,
    require,
    role_file,
)
from catalog import ASPECT, FIVE
from curves import evaluate, fit_library
from reports_io import (
    EXTRA,
    FOLLOWUP,
    check_run,
    joined,
    layout,
    paired,
    percentage,
    read,
    save,
    selection,
)
from common import verified
from evaluate import inputs

SUBSET = EXTRA["stable_class"] + FOLLOWUP["diagnostic_add"]
COMPARATORS = [FIVE, ASPECT, *FOLLOWUP["reference_add"]]
FILES = [
    "transitions",
    "stable_class",
    "vehicle_serial",
    "attribution",
    "pose_condition",
    "paired_features",
]


def serials(name, c, idx, flags):
    records = pd.DataFrame(ext_records())
    require(set(records.label) == set(EXTRA["extra_group"]), "new vehicle types")
    rows = []
    for (cls, code, group), g in records.groupby(["label", "serial", "group"]):
        j = idx["external"][g.index]
        keep = c["pred"][j] == c["label"][j]
        for method, a in flags.items():
            rows.append(
                dict(
                    model=name,
                    vehicle=cls,
                    serial=code,
                    collection=group,
                    method=method,
                    n=len(j),
                    fp=a[j].sum(),
                    fpr=percentage(a[j]),
                    correct=keep.sum(),
                    fp_correct=a[j][keep].sum(),
                    fpr_correct=percentage(a[j][keep]),
                )
            )
    return rows


def subsets(name, c, idx):
    # Archived neighbor predictions: center plus 4 independently classified positions.
    views = bound_pack(OUT / f"{name}_views.npz")["views"][PLAN["models"][name]["n_cal"] :]
    pred = c["pred"][: len(views)]
    neighbors = views.argmax(2)
    same = np.all(neighbors == pred[:, None], axis=1)
    vote = np.all(neighbors != pred[:, None], axis=1) & (
        views.astype(float).mean(1).argmax(1) != pred
    )
    normal = idx["normal"]
    ok = c["pred"] == c["label"]
    panels = {"normal": normal, "wrong": normal[~ok[normal]], "external": idx["external"]}
    stable = {}
    for tag in TAGS:
        j = idx[tag]
        v = j[c["success"][j]]
        i = c["ids"][v]
        require(ok[i].all() and not ok[v].any(), tag)
        panels[tag] = v
        # Both five-position groups are stable and each attacked image retains a single wrong label.
        stable[tag] = v[same[v] & same[i]]
    return panels, stable, vote


def comparisons(name, c, panels, stable, flags):
    changes = []
    for key, alarm in flags.items():
        for role, j in panels.items():
            for base in COMPARATORS:
                changes.append(
                    dict(
                        model=name,
                        role=role,
                        method=key,
                        baseline=base,
                        **paired(flags[base][j], alarm[j]),
                    )
                )
    rows = []
    for role, j in stable.items():
        i = c["ids"][j]
        for key in SUBSET:
            a = flags[key]
            rows.append(
                dict(
                    model=name,
                    attack=role,
                    method=key,
                    original=len(panels[role]),
                    n=len(j),
                    tp=a[j].sum(),
                    tpr=percentage(a[j]),
                    paired_fp=a[i].sum(),
                    paired_fpr=percentage(a[i]),
                    scenes=len(np.unique(c["scene"][i])),
                )
            )
    return changes, rows


def split_components(name, c, panels, vote, scores, flags, prior, params, table):
    out = []
    fold = c["fold"][: len(vote)]
    for key in FOLLOWUP["five_parts"]:
        line = table.loc[key, "threshold"].sort_index().to_numpy()[fold]
        require((line < 1).all() and (line > 0).all(), "branch priority")
        critical = line / (1 - line)
        if key == "raw":
            scale = np.array([params[f"scale{f}"] for f in range(OPT["folds"])])[fold]
            late = scores["curvature_late"][: len(fold)] / scale[:, 0] > critical
            output = scores["curvature_logits"][: len(fold)] / scale[:, 1] > critical
        else:
            parts = pd.read_csv(OUT / f"{name}_self_cuts.csv", float_precision="round_trip")
            late = prior["view_late"] / parts.q_view_late.to_numpy()[fold] > critical
            output = prior["centered"] / parts.q_centered.to_numpy()[fold] > critical
        require(np.array_equal(flags[key][: len(fold)], late | output | vote), "component replay")
        for role, j in panels.items():
            if role == "external":
                continue
            # Mutually exclusive attribution: use calibrated response branches first;
            # only credit the vote if both responses missed.
            a, b, l = late[j], output[j], vote[j]
            out.append(
                dict(
                    model=name,
                    method=key,
                    role=role,
                    n=len(j),
                    hits=(a | b | l).sum(),
                    late_only=(a & ~b).sum(),
                    output_only=(~a & b).sum(),
                    both=(a & b).sum(),
                    vote_only=(~a & ~b & l).sum(),
                    miss=(~a & ~b & ~l).sum(),
                    any_vote=l.sum(),
                )
            )
    return out


def pose_diagnostic(name, c, idx, panels, flags, table):
    src, bank, _, keep, _ = verified(name)
    library = fit_library([src[f"train{i}"][keep] for i in range(3)], bank["az"], bank["groups"])
    rows = []
    for tag in TAGS:
        v = panels[tag]
        i = c["ids"][v]
        raw = bound_pack(role_file(name, tag))
        order = c["pred"][i, None]
        data = [raw[k][c["success"][idx[tag]]] for k in LEVELS[:3]]
        held, _, _ = evaluate(library, data, order, c["az"][v], simple=True)
        for key in FOLLOWUP["pose_held_class"]:
            line = table.loc[key, "threshold"].sort_index().to_numpy()[c["fold"][v]]
            original_class = held[key] > line
            rows.append(
                dict(
                    model=name,
                    attack=tag,
                    method=key,
                    clean_fp=flags[key][i].sum(),
                    **paired(flags[key][v], original_class),
                )
            )
    return rows


def pair_features(name, c, panels, scores):
    angles = read(name, "curves", ["recovered"])["recovered"]
    error = np.abs((angles - c["az"][:, None] + 180) % 360 - 180)
    tol = OPT["curves"]["reliability_deg"]
    data = {
        "pearson": 1 - scores["rel_pearson"],
        "spearman": 1 - scores["rel_rank"],
        "gap": scores["curve_gap"],
        "first": scores["first_late"],
        "second": scores["curvature_late"],
        "relative": scores["relative_late"],
        "early_hit": 100.0 * (error[:, 0] <= tol),
        "middle_hit": 100.0 * (error[:, 1] <= tol),
        "late_hit": 100.0 * (error[:, 2] <= tol),
        "all_hit": 100.0 * np.all(error <= tol, axis=1),
    }
    out = []
    for tag in TAGS:
        v = panels[tag]
        i = c["ids"][v]
        for key, z in data.items():
            out.append(
                dict(
                    model=name,
                    attack=tag,
                    variable=key,
                    n=len(i),
                    normal=z[i].mean(),
                    success=z[v].mean(),
                    normal_median=np.median(z[i]),
                    success_median=np.median(z[v]),
                    increased=percentage(z[v] > z[i]),
                    tied=percentage(z[v] == z[i]),
                )
            )
    return out


def run(name):
    check_run(name)
    c = read(name, "context")
    idx = layout(c)
    prior = inputs(name)[1]
    scores = read(name, "scores")
    flags = read(name, "flags")
    params = read(name, "parameters")
    table = pd.read_csv(DEST / name / "calibration.csv", float_precision="round_trip").set_index(
        ["method", "fold"]
    )
    panels, stable, vote = subsets(name, c, idx)
    changes, sub = comparisons(name, c, panels, stable, flags)
    out = [
        changes,
        sub,
        serials(name, c, idx, flags),
        split_components(name, c, panels, vote, scores, flags, prior, params, table),
        pose_diagnostic(name, c, idx, panels, flags, table),
        pair_features(name, c, panels, scores),
    ]
    for k, data in zip(FILES, out, strict=True):
        save(data, k, model=name)
    print(name, "stable counts", [len(stable[k]) for k in TAGS], flush=True)


def aggregate():
    if not all((DEST / name / "paired_features.csv").exists() for name in MODELS):
        return
    for k in FILES:
        save(joined(k), k)
    vehicle = joined("vehicles")
    serial = joined("vehicle_serial")
    summary = []
    for (model, method), frame in serial.groupby(["model", "method"]):
        subset = vehicle[
            (vehicle.model == model) & (vehicle.method == method) & (vehicle.source == "external")
        ]
        require(frame.fp.sum() == subset.fp.sum() and frame.n.sum() == OPT["external_n"], method)
        summary.append(
            dict(
                model=model,
                method=method,
                n=frame.n.sum(),
                fp=frame.fp.sum(),
                fpr=100 * frame.fp.sum() / frame.n.sum(),
                correct=frame.correct.sum(),
                fpr_correct=100 * frame.fp_correct.sum() / frame.correct.sum(),
                serial_equal=frame.fpr.mean(),
                class_equal=subset.fpr.mean(),
                serial_min=frame.fpr.min(),
                serial_max=frame.fpr.max(),
            )
        )
    save(summary, "vehicle_averages")


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in selection():
            run(name)
        aggregate()
