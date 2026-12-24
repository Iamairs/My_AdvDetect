"""Cross-fit on normal scenes, calibrate on different scenes and export per-image scores."""

import argparse
import time

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

import curvature
import curves
import relations
from observations import collect
from settings import (
    CONFIG,
    DEST,
    HERE,
    MODELS,
    OPT,
    OUT,
    PLAN,
    REF,
    TAGS,
    bound_pack,
    checked,
    ext_records,
    json_write,
    read_json,
    require,
    sha,
)
from common import threshold
from evaluate import auc, pct
from geometry import local, locals_for_grid
from estimator_comparison import measure

CONTROL = yaml.safe_load((HERE / "controls.yaml").read_text("utf8"))
ADDITIONAL = yaml.safe_load((HERE / "additional.yaml").read_text("utf8"))
BASES = ("original", "raw", "self_consensus")


def calcut(fit, cal, test, z, record, series, limit):
    """Fit-independent method or a score vector produced with this fold's fit only."""
    line = threshold(z[cal])
    if not np.isfinite(line):
        raise ValueError("Nonfinite cutoff")
    series[test] = z[test]
    limit[test] = line
    record.update(fit=len(fit), cal=len(cal), threshold=float(line))


def score_folds(parts, folds, fixed, fits, supplements=None):
    """Fit on regular normal images only. Keep the actual calibration scores for each fit."""
    values, limits, lines, parameters, calibration = {}, {}, [], {}, {}
    total = len(folds)
    for f in range(3):
        fit, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
        test = np.flatnonzero(folds == f)
        query = np.arange(total)
        stored = {}
        learned = fits.mappings(fit, query, parameters=stored)
        parameters.update({f"fold{f}_{k}": val for k, val in stored.items()})
        for key, null in (supplements or {}).items():
            par = {}
            learned[key] = null.mappings(fit, query, only_primary=True, parameters=par)["rel_ridge"]
            for suffix in ("coef", "intercept"):
                parameters[f"fold{f}_{key}_{suffix}"] = par[f"rel_ridge_{suffix}"]
        data = {**fixed, **learned}
        data["raw"] = five_raw(data, fit)
        for key, z in data.items():
            if not np.isfinite(z).all():
                raise ValueError(key)
            rec = dict(method=key, fold=f)
            dest = values.setdefault(key, np.full(total, np.nan))
            limit = limits.setdefault(key, np.full(total, np.nan))
            calcut(fit, cal, test, z, rec, dest, limit)
            if key != "vote":
                calibration[f"{key}_{f}"] = z[cal]
            lines.append(rec)
        parameters[f"scale{f}"] = five_scale(data, fit)
        calibration[f"cal_{f}"] = cal
        calibration[f"fit_{f}"] = fit
    return values, limits, lines, parameters, calibration


def five_scale(data, fit):
    return np.array(
        [
            np.quantile(data[key][fit], OPT["curvature"]["normal_quantile"])
            for key in ("curvature_late", "curvature_logits")
        ]
    )


def five_raw(data, fit=None, scale=None):
    """Replay r041 raw: conflict priority + max of normalized raw late/output responses."""
    if scale is None:
        scale = five_scale(data, fit)
    peak = np.maximum(data["curvature_late"] / scale[0], data["curvature_logits"] / scale[1])
    return data["vote"] + peak / (1 + peak)


def build_scores(name, source, simple):
    c = source["context"]
    b = source["bank"]
    t = time.monotonic()
    rel, fits, ref_info = relations.scores(
        source["x"],
        source["x_raw"],
        source["projected"],
        source["reference"],
        b["az"],
        b["groups"],
        c["az"],
        c["pred"],
        simple=simple,
    )
    print(name, "reference", round(time.monotonic() - t, 1), flush=True)
    t = time.monotonic()
    curve, curve_info = curves.scores(
        source["x_raw"],
        source["reference"],
        b["az"],
        b["groups"],
        source["order"],
        c["az"],
        simple=simple,
    )
    print(name, "curves", round(time.monotonic() - t, 1), flush=True)
    energy = curvature.scores(source["raw"])
    energy["relative_late"] = energy["curvature_late"] / np.maximum(
        energy["first_late"], OPT["curvature"]["floor"]
    )
    fixed = {**rel, **curve, **energy, "vote": source["raw"]["vote"].astype(float)}
    # Recompute the third-round detector on these very features for both views.
    table, _ = locals_for_grid(b, source["bank_scene"])
    original = local(table, source["x"], source["order"], c["az"])["soft"]
    if simple:
        fixed["original"] = original
        return fixed, fits, {}, {}
    prior = bound_pack(OUT / "controls" / name / "external.npz")
    fixed["original"] = np.r_[source["original"], prior["original"]]
    err = np.abs(original - fixed["original"])
    require(np.max(err) < OPT["audit_tolerance"], ("frozen geometry", name, err.max()))
    source["audit"]["geometry_max_error"] = float(err.max())
    # Historical five-view was fitted fold-wise; retrieve its actual held-out scores below.
    return fixed, fits, ref_info, curve_info


def replay_five(name, source, values, limits, lines, calibration):
    """Recreate r041 five-view scales with the same clean fold, including held-out vehicles."""
    from evaluate import inputs

    _, prior, _, _, _, _, _ = inputs(name)
    extra = bound_pack(OUT / "controls" / name / "external.npz")
    data = {
        key: np.r_[prior[key], extra[key]] for key in ("view_late", "centered", "flip", "overlap")
    }
    folds = source["context"]["fold"]
    parts = source["parts"]
    key = "self_consensus"
    values[key], limits[key] = (np.full(len(folds), np.nan) for _ in range(2))
    for f in range(3):
        fit, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
        te = np.flatnonzero(folds == f)
        ratio = np.maximum.reduce(
            [
                data[k] / np.quantile(data[k][fit], OPT["curvature"]["normal_quantile"])
                for k in ("view_late", "centered")
            ]
        )
        cf = (data["flip"] == 1) & (data["overlap"] > 0)
        z = cf.astype(float) + ratio / (1 + ratio)
        rec = dict(method=key, fold=f)
        calcut(fit, cal, te, z, rec, values[key], limits[key])
        calibration[f"{key}_{f}"] = z[cal]
        lines.append(rec)
    with np.load(OUT / f"{name}_self.npz") as file:
        for k in ("original", key):
            n = len(file[k])
            require(np.array_equal((values[k] > limits[k])[:n], file[k + "_flag"]), k)


def report_rows(name, c, roles, values, flags):
    rows, extra, by_vehicle = [], [], []
    clean = roles["normal"]
    ext = roles["external"]
    wrong = c["label"][clean] != c["pred"][clean]
    for tag in TAGS:
        j = roles[tag]
        i = c["ids"][j]
        success = c["success"][j]
        baseline = flags["self_consensus"]
        for key, z in values.items():
            alert = flags[key]
            row = measure(
                name,
                tag,
                key,
                z[i],
                z[j],
                alert[i],
                alert[j],
                success,
                wrong[i],
                baseline[j][success],
                baseline[i],
            )
            row.update(
                auc_fold=np.mean(
                    [
                        auc(z[i][c["fold"][i] == t], z[j][success & (c["fold"][j] == t)])
                        for t in range(3)
                    ]
                )
            )
            rows.append(row)
    other = ext_records()
    labels = c["label"][ext]
    for key, alarm in flags.items():
        fp = alarm[ext]
        extra.append(dict(model=name, method=key, n=len(fp), fp=fp.sum(), fpr=pct(fp)))
        for cls in np.unique(labels):
            label = next(a["label"] for a in other if a["idx"] == int(cls))
            for family_name, segment in (("normal", clean), ("external", ext)):
                mask = c["label"][segment] == cls
                correct = mask & (c["pred"][segment] == cls)
                a = alarm[segment]
                by_vehicle.append(
                    dict(
                        model=name,
                        method=key,
                        vehicle=label,
                        source=family_name,
                        n=mask.sum(),
                        fp=a[mask].sum(),
                        fpr=pct(a[mask]),
                        correct=correct.sum(),
                        fp_correct=a[correct].sum(),
                        fpr_correct=pct(a[correct]),
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(extra), pd.DataFrame(by_vehicle)


def compare_reference(name, rows, extra):
    for frame, filename, index in [
        (rows, "metrics.csv", ["model", "method", "attack"]),
        (extra, "external.csv", ["model", "method"]),
    ]:
        other = pd.read_csv(checked(REF / filename))
        prior = other.loc[(other.model == name) & other.method.isin(BASES)].set_index(index)
        current = frame.set_index(index).loc[prior.index]
        for col in prior.columns:
            if col == "group":
                require((prior[col] == current[col]).all(), col)
            else:
                require(
                    np.allclose(prior[col], current[col], rtol=0, atol=1e-10),
                    (col, filename, prior[col] - current[col]),
                )


def diagnostics(name, s, values, details, curves_meta):
    c = s["context"]
    refs = details["references"]
    groups = s["bank"]["groups"][refs]
    dist = np.abs((c["az"][:, None] - s["bank"]["az"][refs] + 180) % 360 - 180)
    recovered = curves_meta["recovered"]
    error = np.abs((c["az"][:, None] - recovered + 180) % 360 - 180)
    tol = OPT["curves"]["reliability_deg"]
    diag = dict(
        max_degrees=dist.max(1),
        classes=np.sum(np.diff(np.sort(groups, axis=1), axis=1) != 0, 1) + 1,
    )
    for k, j in enumerate(("early", "middle", "late")):
        diag[j + "_within15"] = 100.0 * (error[:, k] <= tol)
        diag[j + "_axis15"] = 100.0 * (np.minimum(error[:, k], 180 - error[:, k]) <= tol)
        diag[j + "_mae"] = error[:, k]
    diag["reference_constant"] = np.max(
        np.stack([(np.std(details[k], 1) == 0) for k in ("early", "middle", "deep")]), 0
    )
    diag["pearson"] = 1 - values["rel_pearson"]
    diag["spearman"] = 1 - values["rel_rank"]
    diag["shared_angle_gap"] = values["curve_gap"]
    diag["center_peak"] = 100.0 * (s["raw"]["energy_late"].argmax(1) == 0)
    diag["peak_share"] = values["curvature_focus"]
    rows = []
    for tag, j in s["roles"].items():
        ok = c["label"][j] == c["pred"][j]
        masks = (
            {"success": c["success"][j]}
            if tag in TAGS
            else {"all": np.ones(len(ok), bool), "correct": ok, "wrong": ~ok}
        )
        for subset, mask in masks.items():
            if mask.any():
                rows.append(
                    dict(
                        model=name,
                        role=tag,
                        subset=subset,
                        n=mask.sum(),
                        **{k: np.mean(v[j][mask]) for k, v in diag.items()},
                    )
                )
    return pd.DataFrame(rows)


def extra_controls(s):
    """Exploratory: preserve image membership and shuffle only the bank angle within class."""
    nulls = {}
    if ADDITIONAL["ridge_null"]:
        b = s["bank"]
        for seed in OPT["relations"]["permute_seeds"]:
            az = relations.scramble(b["az"], b["groups"], seed)
            index = relations.select(az, b["groups"], s["context"]["az"])
            a, d = relations.profiles(s["x"], s["projected"], index, (0, 2))
            nulls[f"ridge_aznull_{seed}"] = relations.RelationFits(a, a, d)
    return nulls


def run(name):
    folder = DEST / name
    folder.mkdir(parents=True, exist_ok=True)
    s = collect(name)
    c = s["context"]
    fixed, fits, details, curve_info = build_scores(name, s, False)
    values, limits, lines, params, cal = score_folds(
        s["parts"], c["fold"], fixed, fits, extra_controls(s)
    )
    replay_five(name, s, values, limits, lines, cal)
    # Conflict is solely a replay input, not a detector trained in this experiment.
    for obj in (values, limits):
        obj.pop("vote")
    lines = [x for x in lines if x["method"] != "vote"]
    flags = {k: v > limits[k] for k, v in values.items()}
    rows, extra, vehicle = report_rows(name, c, s["roles"], values, flags)
    compare_reference(name, rows, extra)
    diag = diagnostics(name, s, values, details, curve_info)
    for item, label in (
        (c, "context"),
        (values, "scores"),
        (flags, "flags"),
        (params, "parameters"),
        (cal, "calibration_scores"),
        (details, "profiles"),
        (curve_info, "curves"),
    ):
        np.savez(folder / (label + ".npz"), **item)
    for table, label in (
        (rows, "metrics"),
        (extra, "external"),
        (vehicle, "vehicles"),
        (diag, "diagnostics"),
        (pd.DataFrame(lines), "calibration"),
    ):
        table.to_csv(folder / (label + ".csv"), index=False)
    json_write(
        folder / "audit.json",
        dict(
            inputs=s["audit"],
            checkpoint=PLAN["models"][name]["checkpoint"],
            code={
                p.name: sha(p)
                for p in (
                    CONFIG,
                    HERE / "controls.yaml",
                    HERE / "additional.yaml",
                    *[
                        HERE / (k + ".py")
                        for k in [
                            "settings",
                            "observations",
                            "curvature",
                            "relations",
                            "curves",
                            "run_scores",
                        ]
                    ],
                )
            },
        ),
    )
    print(name, "verified", len(rows), "rows", flush=True)
    print(
        rows.groupby("method")
        .tpr.mean()
        .to_frame()
        .join(extra.set_index("method").fpr.rename("external_fpr"))
        .loc[
            [
                *OPT["primary"],
                "curve_tangent",
                "curvature_logits",
                "curvature_peak",
                "curvature_focus",
                *BASES,
            ]
        ]
        .round(3),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    selection = parser.parse_args().models or MODELS
    with threadpool_limits(1):
        for model in selection:
            require(model in MODELS, model)
            run(model)
