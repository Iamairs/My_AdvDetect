"""Paired scene resampling with calibration uncertainty and post-hoc common ROC comparisons."""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from base056 import TAGS as ALL_TARGETS, check
from capture056 import E
from readout056 import (
    SOURCE,
    PAPER,
    PROJECT,
    NORMS,
    MAIN,
    dataset,
    representation,
    save,
    scores,
)

PLAN = E["bootstrap"]
SETUP = NORMS["bootstrap"]
ALPHA = SETUP["fpr"]
TAGS = PAPER["matched"]
VARIANTS = ["full", *SETUP["targets"]]
OTHER_MODES = ("fixed", "random", "joint")


def draw(rng, scenes):
    labels = np.unique(scenes)
    n = len(labels)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=PLAN["draws"])
    # The first row is the original point estimate.
    return labels, np.vstack((np.ones(n, dtype=int), counts)).astype(np.int32)


def expand(draws, scene):
    groups, counts = draws
    ix = np.searchsorted(groups, scene)
    check(np.array_equal(groups[ix], scene), "unknown scene")
    return counts[:, ix]


def quantile(values, weights, alpha, independent):
    order = np.argsort(values)
    cumulative = weights[:, order].cumsum(axis=1, dtype=np.int32)
    n = cumulative[:, -1].astype(int)
    if independent:
        rank = np.ceil((n + 1) * (1 - alpha)).astype(int)
    else:
        rank = n - np.floor(n * alpha).astype(int)
    check((rank > 0).all() and np.all(rank <= n), "insufficient calibration data")
    index = (cumulative < rank[:, None]).sum(1)
    return values[order[index]]


def rates(values, weights, *cuts):
    """Strict > threshold, including for tied or repeated rows."""
    order = np.argsort(values)
    p = np.c_[np.zeros(len(weights), np.int32), weights[:, order].cumsum(1, dtype=np.int32)]
    check((p[:, -1] > 0).all(), "empty scene sample")
    ans = []
    for cut in cuts:
        pos = np.searchsorted(values[order], cut, side="right")
        ans.append((p[:, -1] - p[np.arange(len(cut)), pos]) / p[:, -1])
    return ans


@dataclass
class Resample:
    fit: np.ndarray
    cal: np.ndarray
    test: np.ndarray
    wcal: np.ndarray
    wtest: np.ndarray
    scenes: tuple


def prepare(data):
    n = data["normal"]
    rng = np.random.default_rng(PLAN["seed"])
    fit, cal, test = (n["fold"] == PROJECT[k] for k in ("train", "calibrate", "test"))
    a = draw(rng, n["scene"][cal])
    b = draw(rng, n["scene"][test])
    return Resample(fit, cal, test, expand(a, n["scene"][cal]), expand(b, n["scene"][test]), b)


def evaluate(data, pack, training, variant, norm, conditions=TAGS):
    key = "full" if variant in OTHER_MODES else variant
    steps = None
    if key.startswith("steps_"):
        steps, key = int(key.split("_")[1]), "full"
    x = representation(data, key, MAIN if key == "raw_logits" else norm, steps)
    if training == "matched":
        jobs = [([t], [t]) for t in conditions]
    elif training == "pooled":
        jobs = [(PROJECT["pooled"], conditions)]
    else:
        check(training == SOURCE, "unexpected protocol")
        jobs = [([SOURCE], [t for t in conditions if t != SOURCE])]
    result = {}
    for fit_tags, targets in jobs:
        z, _, _ = scores(data, x, pack.fit, fit_tags, key)
        cut = quantile(z["normal"][pack.cal], pack.wcal, ALPHA, True)
        roc = quantile(z["normal"][pack.test], pack.wtest, ALPHA, False)
        for name in ["normal", "external", "noise_8"]:
            g = data[name]
            idx = g["fold"] == PROJECT["test"]
            w = expand(pack.scenes, g["scene"][idx])
            result.setdefault(name, []).append(rates(z[name][idx], w, cut)[0])
        for tag in targets:
            g = data[tag]
            idx = g["success"] & (g["fold"] == PROJECT["test"])
            w = expand(pack.scenes, g["scene"][idx])
            true_rate, diagnostic = rates(z[tag][idx], w, cut, roc)
            result[tag] = [true_rate]
            result.setdefault("tpr", []).append(true_rate)
            result.setdefault("same_fpr", []).append(diagnostic)
    return {k: np.mean(v, axis=0) for k, v in result.items()}


def report(result, training, norm):
    rows = []
    for v, values in result.items():
        for name, arr in values.items():
            for kind in ["rate", "full_minus_variant"]:
                if v == "full" and kind == "full_minus_variant":
                    continue
                samples = arr if kind == "rate" else result["full"][name] - arr
                lo, hi = np.quantile(samples[1:], PLAN["percentiles"])
                rows.append(
                    dict(
                        norm=norm,
                        training=training,
                        variant=v,
                        metric=name,
                        quantity=kind,
                        point=samples[0],
                        lo=lo,
                        hi=hi,
                        replicates=len(samples) - 1,
                    )
                )
    return rows


def project8():
    """Compare full, early and non-iterated scores on the eight conditions under one shared head."""
    data = dataset("signed", ALL_TARGETS, ["external"])
    pack = prepare(data)
    rows = []
    for norm in NORMS["compare"]:
        result = {
            v: evaluate(data, pack, "pooled", v, norm, ALL_TARGETS)
            for v in VARIANTS
            if v not in OTHER_MODES
        }
        for values in result.values():
            for name, conditions in (("low", ALL_TARGETS[:3]), ("high", ALL_TARGETS[3:6])):
                values[name] = np.mean([values[t] for t in conditions], axis=0)
            values["high_minus_low"] = values["high"] - values["low"]
        rows.extend(report(result, "pooled", norm))
    save("checks/intervals8", pd.DataFrame(rows))


def run(modes, subset):
    # Each mode uses identical scene and image IDs, including the paired successful cases.
    data = {mode: dataset(mode, TAGS, ["external"]) for mode in ["signed", *modes]}
    ref = data["signed"]
    for mode in modes:
        for t, a in data[mode].items():
            for key in ("ids", "scene", "fold", "success", "label", "pred"):
                check(np.array_equal(a[key], ref[t][key]), (t, key, mode))
    bootstrap = prepare(ref)
    rows = []
    for norm in subset:
        for training in SETUP["protocols"]:
            results = {}
            for variant in VARIANTS:
                if variant in OTHER_MODES and variant not in modes:
                    continue
                source = data[variant] if variant in modes else ref
                results[variant] = evaluate(source, bootstrap, training, variant, norm)
            rows.extend(report(results, training, norm))
            print(
                norm,
                training,
                "mean recall and 95% interval",
                np.round(
                    [
                        results["full"]["tpr"][0],
                        *np.quantile(results["full"]["tpr"][1:], PLAN["percentiles"]),
                    ],
                    4,
                ),
                flush=True,
            )
    folder = (
        "checks"
        if (set(modes) == set(OTHER_MODES) and set(subset) == set(NORMS["compare"]))
        else "partial_checks"
    )
    save(folder + "/intervals", pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", nargs="+", choices=OTHER_MODES, default=OTHER_MODES)
    parser.add_argument("--norms", nargs="+", choices=NORMS["compare"], default=NORMS["compare"])
    parser.add_argument("--project-only", action="store_true")
    args = parser.parse_args()
    project8()
    if not args.project_only:
        run(args.controls, args.norms)
