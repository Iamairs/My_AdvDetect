"""Post-hoc DSS checks. Use the same data and supervised head for the cheap baselines."""

import argparse

import numpy as np
import pandas as pd

from base056 import TAGS, OUT, read, config, check
from capture056 import E, noise_group
from readout056 import (
    SOURCE,
    PAPER,
    PROJECT,
    dataset,
    current_predictions,
    paper_result,
    partition,
    project_result,
    representation,
    select_features,
    save,
    NORMS,
    threshold,
)

PLAN = config("followup.yaml")["analysis"]
FIVE = PAPER["matched"]


def alternative(a, key):
    raw = a["initial"].astype(float)
    if key == "l1_l2":
        return np.c_[select_features(a, norm="l1"), select_features(a, norm="l2")]
    if key == "sorted_raw":
        return np.sort(raw, axis=1)
    if key == "raw_mean":
        return raw.mean(axis=1, keepdims=True)
    if key == "raw_std":
        return raw.std(axis=1, keepdims=True)
    if key == "centered_raw":
        return raw - raw.mean(axis=1, keepdims=True)
    if key == "sorted_plus_dss":
        return np.c_[np.sort(raw, axis=1), select_features(a)]
    raise ValueError(key)


def representations(data, key):
    if key in PLAN["feature_checks"]:
        return {t: alternative(a, key) for t, a in data.items()}
    return representation(data, key)


def trials(tags):
    for t in tags:
        yield "matched", t, [t]
    for source in (SOURCE, "pooled"):
        yield source, source, tags


def study_features(data, tags, prefix):
    paper, study = [], []
    there = current_predictions(data, tags)
    folds = partition(data["normal"])
    for key in PLAN["feature_checks"]:
        v = representations(data, key)
        for label, src, targets in trials(tags):
            rows, _, _, _ = project_result(data, v, targets, src, key)
            for row in rows:
                row.update(training=label, dimension=v["normal"].shape[1])
            study.extend(rows)
            if src == "pooled":
                continue
            for j in range(PAPER["folds"]):
                rows = paper_result(there, v, targets, src, key, folds == j)
                for row in rows:
                    row.update(training=label, variant=key, fold=j)
                paper.extend(rows)
    save(prefix + "alternatives", pd.DataFrame(study))
    save(prefix + "alternatives_paper", pd.DataFrame(paper))
    table = pd.DataFrame(study)
    for label, subset in [("matched", FIVE), (SOURCE, FIVE[1:]), ("pooled", FIVE)]:
        frame = table[
            (table.alpha == PROJECT["fpr"][0]) & (table.training == label) & table.tag.isin(subset)
        ]
        print(label, "macro over", subset)
        print(
            frame.groupby("variant")[["tpr", "common_tpr_at_fpr", "normal", "external", "auc"]]
            .mean()
            .round(4)
        )


def denominator(data, tags, prefix):
    extra = TAGS[-2:]
    paper = current_predictions(data, tags)
    actual = []
    corrected = []
    folds = partition(data["normal"])
    for t in tags:
        a = data[t]
        diff = paper[t]["success"] & ~a["success"]
        margin = np.diff(np.sort(a["initial"], axis=1)[:, -2:], axis=1).ravel()
        for group in ["all", "eval"]:
            chosen = np.ones(len(margin), bool) if group == "all" else a["fold"] == PROJECT["test"]
            actual.append(
                dict(
                    tag=t,
                    group=group,
                    total=chosen.sum(),
                    common=(a["success"] & chosen).sum(),
                    current=(paper[t]["success"] & chosen).sum(),
                    added=(diff & chosen).sum(),
                    added_margin=(
                        np.median(margin[diff & chosen]) if (diff & chosen).any() else np.nan
                    ),
                )
            )
    save(prefix + "selection", pd.DataFrame(actual))
    v = representation(data)
    for name, d in [("common", data), ("current", paper)]:
        for train, src, targets in trials(extra):
            res, _, _, _ = project_result(d, v, targets, src, "full", [PROJECT["fpr"][0]])
            by_tag = {}
            if src != "pooled":
                for k in range(PAPER["folds"]):
                    for r in paper_result(d, v, targets, src, "full", folds == k):
                        by_tag.setdefault(r["tag"], []).append(r["auc"])
            for row in res:
                row.update(
                    training=train,
                    selection=name,
                    paper_auc=np.mean(by_tag[row["tag"]]) if by_tag else np.nan,
                )
            corrected.extend(res)
    save(prefix + "selection_effect", pd.DataFrame(corrected))


def signal_stats(data, tags, prefix):
    rows = []
    for tag, a in data.items():
        idx = a["fold"] == PROJECT["test"]
        if tag in tags:
            idx &= a["success"]
        raw = np.sort(a["initial"][idx].astype(float), axis=1)
        rows.append(
            dict(
                tag=tag,
                n=len(raw),
                logit_mean_median=np.median(raw.mean(1)),
                logit_std_median=np.median(raw.std(1)),
                top_median=np.median(raw[:, -1]),
                margin_median=np.median(raw[:, -1] - raw[:, -2]),
                classified_correct=np.mean(a["pred"][idx] == a["label"][idx]),
            )
        )
    save(prefix + "raw_outputs", pd.DataFrame(rows))


def breakdown(data, tags, prefix):
    """Report clean subgroups, paired errors and which images survive all rounds."""
    labels = read(OUT / "inputs.json")["classes"]
    ext = data["external"]
    n = data["normal"]
    alarm_rows, changes, recover = [], [], []
    for train, src, targets in trials(tags):
        for key in (
            "full",
            "l1_l2",
            "logits",
            "raw_logits",
            "sorted_raw",
            "sorted_plus_dss",
            "margin",
        ):
            # Controls without a fitted readout are shared by all sources.
            if key == "margin" and src != SOURCE:
                continue
            values = representations(data, key)
            alpha = PROJECT["fpr"][0]
            _, z, _, thresholds = project_result(data, values, targets, src, key, [alpha])
            cut = thresholds[str(alpha)]
            info = dict(training=train, source=src, variant=key)
            for t, b in [("normal", n), ("external", ext)]:
                held = b["fold"] == PROJECT["test"]
                good = b["label"] == b["pred"]
                groups = {"all": held, "correct": held & good, "incorrect": held & ~good}
                if t == "external":
                    for j in np.unique(b["label"]):
                        check(labels[j] in PROJECT["external"], "unknown vehicle class")
                        groups[labels[j]] = held & (b["label"] == j)
                        groups[labels[j] + "_correct"] = groups[labels[j]] & good
                for name, sel in groups.items():
                    alarm_rows.append(
                        dict(
                            **info,
                            tag=t,
                            group=name,
                            n=sel.sum(),
                            fp=(z[t][sel] > cut).sum(),
                            fpr=(z[t][sel] > cut).mean(),
                        )
                    )
            for t in targets:
                b = data[t]
                j = (b["fold"] == PROJECT["test"]) & b["success"]
                pred = b["logits"][j, :, 0].argmax(-1)
                correct = pred == b["label"][j, None]
                alarm = z[t][j] > cut
                for name, sel in {
                    "all": np.ones(len(pred), bool),
                    "ever_correct": correct.any(1),
                    "always_wrong": ~correct.any(1),
                    "end_correct": correct[:, -1],
                    "end_wrong": ~correct[:, -1],
                    "unchanged": (pred == b["pred"][j, None]).all(1),
                }.items():
                    recover.append(
                        dict(
                            **info,
                            tag=t,
                            group=name,
                            n=sel.sum(),
                            tp=alarm[sel].sum(),
                            tpr=alarm[sel].mean() if sel.any() else np.nan,
                        )
                    )
                if key != "full" or train != "matched":
                    continue
                ids = b["ids"][j]
                noisy = data[noise_group(t)]
                qi = ids if len(noisy["ids"]) == len(n["ids"]) else np.flatnonzero(j)
                check(np.array_equal(noisy["ids"][qi], ids), "noise indices")
                for step in range(pred.shape[1]):
                    for name, arr, idx in [
                        ("normal", n, ids),
                        ("noisy", noisy, qi),
                        ("affected", b, j),
                    ]:
                        f = arr["features"][idx, step, :, 0, 0]
                        changes.append(
                            dict(
                                tag=t,
                                source=src,
                                training=train,
                                group=name,
                                step=step + 1,
                                n=len(f),
                                pixels=f[:, 0].mean(),
                                logits=f[:, 1].mean(),
                            )
                        )
    save(prefix + "alarms", pd.DataFrame(alarm_rows))
    save(prefix + "recovery", pd.DataFrame(recover))
    save(prefix + "paired_trajectories", pd.DataFrame(changes))


def run(short):
    tags = FIVE if short else TAGS
    extra = ["external"] if short else ["external", *E["noise"]["additional"]]
    data = dataset("signed", tags, extra)
    folder = "partial_checks/" if short else "checks/"
    denominator(data, tags, folder)
    signal_stats(data, tags, folder)
    noise_thresholds(data, tags, folder)
    breakdown(data, tags, folder)
    study_features(data, tags, folder)


def noise_thresholds(data, tags, folder):
    """The stress threshold must control both calibration strata separately."""
    cfg = NORMS["noise_calibration"]
    noise = cfg["noise"]
    alpha = cfg["alpha"]
    reference = data["normal"]
    cal = reference["fold"] == PROJECT["calibrate"]
    test = reference["fold"] == PROJECT["test"]
    check(np.array_equal(reference["ids"], data[noise]["ids"]), "calibration alignment")
    group = ["normal", noise, "external", *(t for t in E["noise"]["additional"] if t in data)]
    rows = []
    for norm in cfg["variants"]:
        v = representation(data, norm=norm)
        for src in (SOURCE, "pooled"):
            _, z, _, cuts = project_result(data, v, tags, src, "full", [alpha])
            clean_cut = cuts[str(alpha)]
            noisy_cut = threshold(z[noise][cal], alpha)
            for policy, cut in [("normal", clean_cut), ("both", max(clean_cut, noisy_cut))]:
                stats = dict(
                    norm=norm,
                    source=src,
                    calibration=policy,
                    cut=cut,
                    cal_normal=(z["normal"][cal] > cut).mean(),
                    cal_noise=(z[noise][cal] > cut).mean(),
                )
                for t in group + tags:
                    k = data[t]["fold"] == PROJECT["test"]
                    if t in tags:
                        k &= data[t]["success"]
                    if t in ("normal", noise):
                        check(np.array_equal(k, test), "wrong test scene")
                    alarms = z[t][k] > cut
                    rows.append(
                        dict(**stats, tag=t, n=k.sum(), count=alarms.sum(), rate=alarms.mean())
                    )
    save(folder + "noise_calibration", pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--five", action="store_true")
    parser.add_argument("--control-noise", nargs="+", choices=["random", "fixed", "joint"])
    args = parser.parse_args()
    if args.control_noise:
        for mode in args.control_noise:
            d = dataset(mode, FIVE, ["external"])
            noise_thresholds(d, FIVE, "checks/" + mode + "_")
    else:
        run(args.five)
