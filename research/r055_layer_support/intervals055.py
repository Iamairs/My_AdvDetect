"""Paired scene bootstrap. Refit the clean calibration cut but keep networks and scale fixed."""

import numpy as np
import pandas as pd

from source055 import P, TAGS, require
from report055 import load_validation, measure, save, KEY, REF, V


def resample(rng, scene, repetitions):
    groups = np.unique(scene)
    counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=repetitions)
    return groups, counts.astype(np.int32)


def weighted_cuts(values, weights, alpha):
    """Column w is the multiplicity of each row in one bootstrap draw."""
    order = np.argsort(values)
    cumulative = weights[:, order].cumsum(1, dtype=np.int32)
    k = np.ceil((cumulative[:, -1] + 1) * (1 - alpha)).astype(int)
    require(np.all(k <= cumulative[:, -1]), "empty calibration draw")
    return values[order[(cumulative < k[:, None]).sum(1)]]


def weighted_rate(values, weights, cuts):
    order = np.argsort(values)
    c = np.c_[np.zeros(len(cuts), np.int32), weights[:, order].cumsum(1, dtype=np.int32)]
    require(np.all(c[:, -1] > 0), "empty stratum")
    idx = np.searchsorted(values[order], cuts, side="right")
    return (c[:, -1] - c[np.arange(len(cuts)), idx]) / c[:, -1]


def bootstrap(data, raw):
    rng = np.random.default_rng(P["seed"])
    k = P["bootstrap"]
    cal, w = resample(rng, data["cal"]["scene"], k)
    groups, counts = resample(rng, data["normal"]["scene"], k)
    wc = w[:, np.searchsorted(cal, data["cal"]["scene"])]
    results = {}
    for key in [KEY, *REF]:
        cut = weighted_cuts(raw["cal"][key], wc, P["alpha"])
        rates = {}
        for tag in ["normal", "external", *TAGS]:
            a = data[tag]
            keep = a["success"] if tag in TAGS else slice(None)
            scene = a["scene"][keep]
            ix = np.searchsorted(groups, scene)
            require(np.array_equal(groups[ix], scene), "unknown scene")
            rates[tag] = weighted_rate(raw[tag][key][keep], counts[:, ix], cut)
        rates["six"] = np.mean([rates[tag] for tag in TAGS[:6]], axis=0)
        rates["tpr"] = np.mean([rates[tag] for tag in TAGS], axis=0)
        results[key] = rates
    rows = []
    for key, rates in results.items():
        for metric, v in rates.items():
            for kind, arr in (("rate", v), ("primary_minus_baseline", results[KEY][metric] - v)):
                if kind != "rate" and key == KEY:
                    continue
                lo, med, hi = np.quantile(arr, [0.025, 0.5, 0.975])
                rows.append(
                    dict(method=key, quantity=kind, metric=metric, lo=lo, median=med, hi=hi, n=k)
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main, aux = V["main_pair"]
    data = load_validation(main)
    raw, _ = measure(data, main, aux)
    intervals = bootstrap(data, raw)
    save("intervals", intervals)
    for m in (KEY, "pid", "energy", "relative_margin", "fixed_product"):
        kind = "rate" if m == KEY else "primary_minus_baseline"
        sel = intervals[(intervals.method == m) & (intervals.quantity == kind)]
        print(
            m,
            kind,
            (100 * sel.set_index("metric").loc[["tpr", "normal", "external"], ["lo", "hi"]])
            .round(2)
            .to_dict("index"),
        )
