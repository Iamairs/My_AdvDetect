"""Cross-fitted normal response estimates on frozen MSTAR detector outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import comparators as archive
import orbit
from common import (
    CFG,
    EPS,
    MODELS,
    OUT,
    P,
    PLAN,
    ROOT,
    SUP,
    read_json,
    require,
    sha,
    split,
    threshold,
)
from decision import fold_array, split_ids
from evaluate import inputs, family, auc, pct, cut_for_roc
from self_reference import SELF
from stress_inputs import X

CONFIG = Path(__file__).with_suffix(".yaml")
OPT = yaml.safe_load(CONFIG.read_text("utf8"))
DEST = ROOT / OPT["output"]
BASE = OPT["baseline"]
EXTRA = OPT["extra_clean"]
REGRESSORS = {"ridge": Ridge, "knn": KNeighborsRegressor, "forest": RandomForestRegressor}
METRICS = ["tpr", "fpr", "fpr_wrong", "auc", "tpr5", "fpr5", "tpr_all", "auc_all"]


def load_bound(path):
    meta = read_json(path.with_suffix(".json"))
    require(meta["sha256"] == sha(path), path)
    for file, digest in meta["binding"].items():
        folder = OUT if file.endswith(".json") else CONFIG.parent
        require(sha(folder / file) == digest, file)
    return archive.saved(path)


def features(name, scores, info, roles):
    extra = load_bound(OUT / "controls" / name / f"{EXTRA}.npz")
    keys = [*OPT["predictors"], "view_late", "centered", "flip", "overlap", "original", "estimated"]
    data = {k: np.r_[scores[k], extra[k]] for k in keys}
    items = []
    for tag in [*roles, EXTRA]:
        z = load_bound(OUT / "orbit" / name / f"{tag}.npz")
        pred = extra["pred"] if tag == EXTRA else info["order"][roles[tag], 0]
        require(np.array_equal(z["original"], pred), tag)
        items.append(z)
    site = {k: np.concatenate([z[k] for z in items]) for k in items[0]}
    return data, site


def estimate(data, site, train, query):
    """Regress the log of the larger normalized response, keeping the conflict rule."""

    def log_energy(key):
        return np.log(np.maximum(data[key], EPS))

    x = np.column_stack([log_energy(k) for k in OPT["predictors"]])
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x)
    units = {k: np.quantile(data[k][train], SELF["quantile"]) for k in ("view_late", "centered")}
    require(min(units.values()) > EPS, "positive scale")
    peak = np.maximum.reduce([data[k] / val for k, val in units.items()])
    y = np.log(np.maximum(peak, EPS))
    conflict = ((data["flip"][query] == 1) & (data["overlap"][query] > 0)).astype(float)
    values = {k: data[k][query] for k in ("original", "estimated", "view_late")}
    values["deep_and_output"] = peak[query]
    values[BASE] = conflict + peak[query] / (1 + peak[query])
    for key, params in OPT["regressors"].items():
        estimator = REGRESSORS[key](**params).fit(x[train], y[train])
        values[key] = conflict + expit(y[query] - estimator.predict(x[query]))
    levels = orbit.scale(site, train, SELF["quantile"])
    controls = orbit.score(site, query, levels, OPT["orbit_controls"])
    values.update(controls)
    return values, units


def calibrate(name, data, site, folds, parts):
    values, flags, records = {}, {}, []
    for f in range(3):
        train, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
        test = np.flatnonzero(folds == f)
        query = np.r_[cal, test]
        batch, units = estimate(data, site, train, query)
        for key, z in batch.items():
            require(np.isfinite(z).all(), key)
            line = threshold(z[: len(cal)])
            values.setdefault(key, np.full(len(folds), np.nan))[test] = z[len(cal) :]
            flags.setdefault(key, np.zeros(len(folds), bool))[test] = z[len(cal) :] > line
            records.append(
                dict(
                    model=name,
                    fold=f,
                    method=key,
                    fit=len(train),
                    cal=len(cal),
                    threshold=line,
                    **units,
                )
            )
    require(np.array_equal(flags.pop("standard"), flags[BASE]), "independent replay")
    values.pop("standard")
    require(np.array_equal(flags.pop("centered_no_vote"), flags["deep_and_output"]), "no vote")
    values.pop("centered_no_vote")
    with np.load(OUT / f"{name}_self.npz") as saved:
        for key in archive.RULE["current"]:
            require(np.array_equal(flags[key][: len(saved[key])], saved[key + "_flag"]), key)
    return values, flags, records


def measure(name, tag, method, clean, attack, alert, detected, mask, wrong, five, five_clean):
    hit = detected[mask]
    z = attack[mask]
    line = cut_for_roc(clean)
    require(np.isfinite(clean).all() and np.isfinite(attack).all() and len(z), method)
    return dict(
        model=name,
        attack=tag,
        group=family(tag),
        method=method,
        n=len(clean),
        pos=len(z),
        wrong=wrong.sum(),
        fp=alert.sum(),
        wrong_fp=alert[wrong].sum(),
        tp=hit.sum(),
        tp_five_only=(five & ~hit).sum(),
        tp_method_only=(hit & ~five).sum(),
        fp_five_only=(five_clean & ~alert).sum(),
        fp_method_only=(alert & ~five_clean).sum(),
        tpr=pct(hit),
        fpr=pct(alert),
        fpr_wrong=pct(alert[wrong]),
        auc=auc(clean, z),
        tpr5=pct(z > line),
        fpr5=pct(clean > line),
        tpr_all=pct(detected),
        auc_all=auc(clean, attack),
    )


def repeat_splits(name, scenes, data, site, ids, roles, masks):
    """Keep attack successes fixed while resplitting the regular clean scenes."""
    rows = []
    methods = [BASE, *OPT["regressors"], "raw"]
    for seed in range(X["initial_seed"], X["initial_seed"] + X["repeats"]):
        parts = split_ids(scenes, seed)
        folds = fold_array(len(scenes), parts)[ids]
        flags = {k: np.zeros(len(ids), bool) for k in methods}
        for f in range(3):
            train, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
            ix = np.flatnonzero(folds == f)
            batch, _ = estimate(data, site, train, np.r_[cal, ix])
            for k in methods:
                z = batch[k]
                flags[k][ix] = z[len(cal) :] > threshold(z[: len(cal)])
        for tag, mask in masks.items():
            j = roles[tag]
            for key, alarm in flags.items():
                rows.append(
                    dict(
                        model=name,
                        attack=tag,
                        seed=seed,
                        method=key,
                        tpr=pct(alarm[j][mask]),
                        fpr=pct(alarm[ids[j]]),
                    )
                )
    return rows


def compare(name):
    ev, scores, info, ids, roles, ok, success = inputs(name)
    parts = split(ev["scene"])
    fold = fold_array(len(ok), parts)
    require(all(len(np.unique(fold[ev["scene"] == s])) == 1 for s in np.unique(ev["scene"])), name)
    ext = read_json(OUT / "unseen_serials.json")
    folds = np.r_[fold[ids], [r["fold"] for r in ext]]
    data, site = features(name, scores, info, roles)
    values, flags, cuts = calibrate(name, data, site, folds, parts)
    regular = archive.standard(name, ev, ok)
    l2, pred = archive.historical_l2(name, "normal", np.arange(len(ok)))
    require(np.array_equal(pred, ev["predictions"][0]), "normal cache")
    rows, masks = [], {}
    for tag, j in roles.items():
        if tag == "normal":
            continue
        i = ids[j]
        mask = success[j].copy()
        if tag in P["supplementary"]:
            neg = l2
            pos, pred = archive.historical_l2(name, tag, i)
            with np.load(SUP.parent / name / f"{tag}_scores.npz") as saved:
                require(np.array_equal(pred, saved["predictions"]), tag)
            mask &= pred != ev["label"][i]
        else:
            neg, pos = regular["normal"], regular[tag]
        masks[tag] = mask
        checks = mask, ~ok[i], flags[BASE][j][mask], flags[BASE][i]
        for k, z in values.items():
            rows.append(measure(name, tag, k, z[i], z[j], flags[k][i], flags[k][j], *checks))
        for k, clean in neg.items():
            lines = np.array([threshold(clean[parts[(f + 1) % 3]]) for f in range(3)])[fold[i]]
            rows.append(
                measure(name, tag, k, clean[i], pos[k], clean[i] > lines, pos[k] > lines, *checks)
            )
    extra = []
    for k, alarms in flags.items():
        a = alarms[len(ids) :]
        require(len(a) == len(ext), "serial order")
        extra.append(dict(model=name, method=k, n=len(a), fp=a.sum(), fpr=pct(a)))
    print(name, "paired conditions verified", flush=True)
    return rows, extra, cuts, repeat_splits(name, ev["scene"], data, site, ids, roles, masks)


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    records, external, cuts, repeats = [], [], [], []
    for name in MODELS:
        a, b, c, r = compare(name)
        records.extend(a)
        external.extend(b)
        cuts.extend(c)
        repeats.extend(r)
    q = pd.DataFrame(records)
    index = ["model", "attack", "method"]
    history = pd.read_csv(OUT / "comparators.csv").set_index(index)
    replay = q.set_index(index).loc[history.index]
    for k in ["pos", "tp", "fp", "wrong_fp", "tp_five_only", "tp_method_only", *METRICS]:
        require(np.allclose(replay[k], history[k], rtol=0, atol=1e-10), k)
    require(not q.duplicated(index).any(), "unique cells")
    for _, g in q.groupby(index[:2]):
        ref = g[g.method == BASE].iloc[0]
        require(g.pos.nunique() == 1 and g.n.nunique() == 1, "same samples")
        require((ref.tp + g.tp_method_only - g.tp_five_only == g.tp).all(), "paired TP")
        require((ref.fp + g.fp_method_only - g.fp_five_only == g.fp).all(), "paired FP")
    ext = pd.DataFrame(external)
    q.to_csv(DEST / "metrics.csv", index=False)
    ext.to_csv(DEST / "external.csv", index=False)
    pd.DataFrame(cuts).to_csv(DEST / "calibration.csv", index=False)
    repeat = pd.DataFrame(repeats)
    repeat.to_csv(DEST / "repeat.csv", index=False)
    by_seed = repeat.groupby(["model", "seed", "method"]).tpr.mean().unstack()
    all_models = by_seed.groupby("seed").mean()
    all_models["model"] = "macro"
    by_seed = pd.concat([by_seed, all_models.reset_index().set_index(["model", "seed"])])
    diff = by_seed.subtract(by_seed[BASE], axis=0)
    diff.groupby("model").agg(["mean", "min", "max"]).to_csv(DEST / "repeat_delta.csv")
    for group in [["model", "group"], ["attack"], ["model"], ["group"], []]:
        mean = q.groupby(group + ["method"])[METRICS].mean()
        mean.to_csv(DEST / ("_".join(group or ["overall"]) + ".csv"))
    for metric in ["tpr", "auc", "tpr5"]:
        q.pivot(index=["model", "method"], columns="attack", values=metric).to_csv(
            DEST / f"matrix_{metric}.csv"
        )
    meta = dict(
        data=CFG["data"],
        models=PLAN["models"],
        alpha=CFG["alpha"],
        seed=CFG["seed"],
        sklearn=sklearn.__version__,
        inputs=archive.AUDIT,
        parameters={
            p.name: sha(p)
            for p in [
                CONFIG,
                Path(__file__),
                OUT / "comparators.csv",
                *[
                    CONFIG.parent / k
                    for k in [
                        "comparators.yaml",
                        "protocol.yaml",
                        "self_reference.yaml",
                        "orbit.yaml",
                        "extension.yaml",
                    ]
                ],
            ]
        },
    )
    (DEST / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf8")
    print(len(q), "cells,", len(history), "historical matches")
    print(
        q.groupby(["method", "group"])
        .tpr.mean()
        .unstack()
        .join(ext.groupby("method").fpr.mean())
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
