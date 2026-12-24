"""Calibrate alternate false-positive targets on the correct fit-specific clean fold."""

from math import ceil

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from settings import HERE, DEST, OPT, TAGS, MODELS, require, sha, json_write
from reports_io import GROUPS, layout, read, save, check_run, percentage

CFG = HERE / "operating_points.yaml"
RULE = yaml.safe_load(CFG.read_text("utf-8"))
KEYS = RULE["methods"]
TARGETS = RULE["targets_percent"]
REFERENCE = int(100 * OPT["fpr"])


def thresholds(cal, target):
    n = len(cal)
    # Use an integer expression to avoid rounding just above an integer rank.
    rank = ((n + 1) * (100 - target) + 99) // 100
    require(1 <= rank <= n and np.all(np.isfinite(cal)), "insufficient calibration")
    level = np.partition(cal, rank - 1)[rank - 1]
    return rank, level


def run(name):
    check_run(name)
    c = read(name, "context")
    idx = layout(c)
    u = idx["normal"]
    e = idx["external"]
    wrong = u[c["pred"][u] != c["label"][u]]
    cal = read(name, "calibration_scores")
    scores = read(name, "scores", KEYS)
    previous = read(name, "flags", KEYS)
    rows, cuts = [], []
    for key in KEYS:
        last = np.zeros(len(c["fold"]), dtype=bool)
        for target in TARGETS:
            alarm = np.zeros_like(last)
            for f in range(OPT["folds"]):
                fit, sub = cal[f"fit_{f}"], cal[f"cal_{f}"]
                test = c["fold"] == f
                require(
                    np.all(c["role"][sub] == "normal") and np.all(c["fold"][sub] == (f + 1) % 3),
                    "calibration split",
                )
                require(
                    not np.intersect1d(c["scene"][test], c["scene"][sub]).size, "overlapping scenes"
                )
                require(
                    not np.intersect1d(c["scene"][fit], c["scene"][sub]).size,
                    "training and calibration overlap",
                )
                x = cal[f"{key}_{f}"]
                require(len(x) == len(sub), key)
                rank, line = thresholds(x, target)
                alarm[test] = scores[key][test] > line
                cuts.append(
                    dict(
                        model=name,
                        method=key,
                        target=target,
                        fold=f,
                        n=len(x),
                        rank=rank,
                        threshold=line,
                        cal_fp=(x > line).sum(),
                    )
                )
            if target == REFERENCE:
                require(np.array_equal(alarm, previous[key]), (name, key, "original decision"))
            require(np.all(~last | alarm), "nonmonotone decision")
            last = alarm
            for tag in TAGS:
                j = idx[tag]
                p = j[c["success"][j]]
                clean = c["ids"][j]
                rows.append(
                    dict(
                        model=name,
                        method=key,
                        target=target,
                        attack=tag,
                        pos=len(p),
                        tp=alarm[p].sum(),
                        tpr=percentage(alarm[p]),
                        n=len(clean),
                        fp=alarm[clean].sum(),
                        fpr=percentage(alarm[clean]),
                        normal_n=len(u),
                        normal_fp=alarm[u].sum(),
                        regular=percentage(alarm[u]),
                        wrong_n=len(wrong),
                        wrong_fp=alarm[wrong].sum(),
                        wrong=percentage(alarm[wrong]),
                        external_n=len(e),
                        external_fp=alarm[e].sum(),
                        external=percentage(alarm[e]),
                    )
                )
    return rows, cuts


def verify(name, q, cuts):
    """Independently count strict exceedances, including ties and the two short panels."""
    q = q[q.model == name].set_index(["target", "method", "attack"])
    cut = cuts[cuts.model == name].set_index(["target", "method", "fold"])
    c = read(name, "context")
    idx = layout(c)
    scores = read(name, "scores", KEYS)
    calibration = read(name, "calibration_scores")
    for target in TARGETS:
        for key in KEYS:
            above = []
            for f in range(OPT["folds"]):
                raw = np.sort(calibration[f"{key}_{f}"])
                rank = ceil((len(raw) + 1) * (100 - target) / 100)
                row = cut.loc[(target, key, f)]
                require(row["rank"] == rank and row.threshold == raw[rank - 1], "cutoff order")
                require(
                    row.cal_fp == len(raw) - np.searchsorted(raw, row.threshold, side="right"),
                    "ties",
                )
                j = np.flatnonzero(c["fold"] == f)
                above.append(j[scores[key][j] > row.threshold])
            picked = np.concatenate(above)
            clean, other = idx["normal"], idx["external"]
            wrong = clean[c["pred"][clean] != c["label"][clean]]
            for t in TAGS:
                r = q.loc[(target, key, t)]
                j = idx[t]
                ok = j[c["success"][j]]
                require(len(ok) == r.pos and len(c["ids"][j]) == r.n, "denominator")
                for k, use in [
                    ("tp", ok),
                    ("fp", c["ids"][j]),
                    ("normal_fp", clean),
                    ("external_fp", other),
                    ("wrong_fp", wrong),
                ]:
                    require(
                        np.count_nonzero(np.isin(use, picked)) == r[k], (name, key, target, t, k)
                    )


def main():
    require(TARGETS == sorted(set(TARGETS)) and REFERENCE in TARGETS, "targets")
    pieces = [run(name) for name in MODELS]
    q, cuts = [pd.DataFrame([v for rows in block for v in rows]) for block in zip(*pieces)]
    require(len(q) == len(TARGETS) * len(MODELS) * len(TAGS) * len(KEYS), "panel count")
    for name in MODELS:
        verify(name, q, cuts)
    old = pd.read_csv(DEST / "metrics.csv", encoding="utf-8-sig")
    ids = ["model", "method", "attack"]
    test = q[q.target == REFERENCE].set_index(ids)
    ref = old.set_index(ids).loc[test.index]
    for k in ["n", "fp", "pos", "tp", "tpr", "fpr"]:
        np.testing.assert_allclose(test[k], ref[k], atol=1e-10, rtol=0)
    aggregates = []
    for name in ["macro", *MODELS]:
        x = q if name == "macro" else q[q.model == name]
        for (key, target), group in x.groupby(["method", "target"]):
            once = group[group.attack == TAGS[0]]
            pp = {
                scope: group.loc[group.attack.isin(tags), "tpr"].mean()
                for scope, tags in GROUPS.items()
            }
            aggregates.append(
                dict(
                    model=name,
                    method=key,
                    target=target,
                    **pp,
                    **{k: once[k].mean() for k in ["regular", "wrong", "external"]},
                    **{
                        k: once[k].sum()
                        for k in [
                            "normal_n",
                            "normal_fp",
                            "wrong_n",
                            "wrong_fp",
                            "external_n",
                            "external_fp",
                        ]
                    },
                )
            )
    a = save(aggregates, "operating_summary")
    save(q, "operating_cells")
    save(cuts, "operating_calibration")
    json_write(
        DEST / "operating_verification.json",
        dict(
            rows=len(q),
            cuts=len(cuts),
            means=len(a),
            verified_at_five=len(test),
            code={p.name: sha(p) for p in [CFG, HERE / "operating_points.py"]},
            tables={
                k: sha(DEST / (k + ".csv"))
                for k in ["operating_summary", "operating_cells", "operating_calibration"]
            },
        ),
    )
    print(
        a[
            (a.model == "macro")
            & a.method.isin(
                [
                    "self_consensus",
                    "curvature_late",
                    "curvature_logits",
                    "relative_late",
                    "original",
                    "raw",
                ]
            )
        ][["method", "target", "all", "six", "l2", "regular", "external"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
