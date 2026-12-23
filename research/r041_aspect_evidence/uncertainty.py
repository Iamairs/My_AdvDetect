"""Fixed-decision scene bootstrap, plus independent repeats of all calibration roles."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import OUT, P, MODELS, require
from evaluate import inputs, family, auc
from self_reference import SELF


def weighted_auc(neg, pos, a, b):
    # For each positive, sum weights of strictly smaller negatives and half of ties.
    order = neg.argsort()
    left = np.searchsorted(neg[order], pos, side="left")
    right = np.searchsorted(neg[order], pos, side="right")
    trace = []
    for sl in np.array_split(np.arange(len(a)), 20):
        x = a[sl][:, order]
        y = b[sl]
        cs = np.zeros((len(sl), len(order) + 1), np.int32)
        np.cumsum(x, axis=1, dtype=np.int32, out=cs[:, 1:])
        wins = np.einsum("ij,ij->i", cs[:, left] + cs[:, right], y, dtype=np.float64)
        trace.append(wins / (2 * cs[:, -1] * y.sum(1)))
    return np.concatenate(trace)


def draws():
    n = P["statistics"]["bootstrap_repeats"]
    seed = P["statistics"]["bootstrap_seed"]
    scenes = None
    methods = SELF["bootstraps"]
    records = {}
    for name in MODELS:
        ev, scores, info, ids, roles, ok, success = inputs(name)
        new, inv = np.unique(ev["scene"], return_inverse=True)
        if scenes is None:
            scenes = new
            weights = (
                np.random.default_rng(seed)
                .multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=n)
                .astype(np.int16)
            )
            weights = np.vstack([np.ones((1, len(scenes)), np.int16), weights])
        require(np.array_equal(new, scenes), "common scene set")
        with np.load(OUT / f"{name}_self.npz") as state:
            z = {k: state[k] for k in methods}
            flags = {k: state[k + "_flag"] for k in methods}
        old = pd.read_csv(OUT / "self.csv")
        for role in P["roles"][1:]:
            j = roles[role]
            a = ids[j]
            b = np.arange(j.start, j.stop)[success[j]]
            wrong = ~ok[a]
            wa = weights[:, inv[a]]
            wb = weights[:, inv[ids[b]]]
            nw = wa[:, wrong].sum(1)
            for key in methods:
                stop = flags[key]
                fpr = 100 * (wa @ stop[a].astype(float)) / wa.sum(1)
                wrong_rate = 100 * (wa[:, wrong] @ stop[a[wrong]].astype(float)) / nw
                tpr = 100 * (wb @ stop[b].astype(float)) / wb.sum(1)
                base = old[(old.model == name) & (old.method == key) & (old.attack == role)].iloc[0]
                series = dict(tpr=tpr, fpr=fpr, fpr_wrong=wrong_rate)
                if key in ["original", "centered", "union", "self_consensus", "view_late"]:
                    series["auc"] = weighted_auc(z[key][a], z[key][b], wa, wb)
                for field, trace in series.items():
                    require(np.isfinite(trace).all() and abs(trace[0] - base[field]) < 1e-8, field)
                    records[name, role, key, field] = trace
        print(name, flush=True)
    return records


def report(records):
    out = []
    for models in [MODELS, *[[name] for name in MODELS]]:
        model = "macro" if len(models) > 1 else models[0]
        for group in ["primary", "secondary", "supplementary"]:
            for key in SELF["bootstraps"]:
                for field in ["auc", "tpr", "fpr", "fpr_wrong"]:
                    if (models[0], P[group][0], key, field) not in records:
                        continue

                    def average(k):
                        return np.mean(
                            [records[net, role, k, field] for net in models for role in P[group]],
                            axis=0,
                        )

                    for reference in ["none", "original", "centered"]:
                        if key == reference:
                            continue
                        stat = average(key)
                        if reference != "none":
                            stat -= average(reference)
                        lo, hi = np.quantile(stat[1:], [0.025, 0.975])
                        out.append(
                            dict(
                                model=model,
                                group=group,
                                method=key,
                                reference=reference,
                                metric=field,
                                estimate=stat[0],
                                lo=lo,
                                hi=hi,
                            )
                        )
    q = pd.DataFrame(out)
    q.to_csv(OUT / "scene_intervals.csv", index=False)
    print(
        q.query("model=='macro' and method=='self_consensus' and reference=='original'")
        .round(4)
        .to_string(index=False)
    )
    repeated = pd.concat([pd.read_csv(OUT / f) for f in ["self_repeat.csv", "repeats.csv"]])
    measures = ["fpr", "fpr_wrong", "tpr"]
    group = repeated.groupby(["group", "seed", "method"])[measures].mean()
    table = (
        group.reset_index()
        .groupby(["group", "method"])[measures]
        .agg(["mean", "std", "min", "max"])
    )
    table.columns = ["_".join(k) for k in table.columns]
    table.to_csv(OUT / "repeated_calibration.csv")


if __name__ == "__main__":
    with threadpool_limits(1):
        report(draws())
