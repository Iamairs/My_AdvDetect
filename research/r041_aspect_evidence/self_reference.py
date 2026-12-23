"""Exploratory combination of location response and consistent label disagreement."""

import sys
import numpy as np
import pandas as pd
import yaml
from common import P, CFG, HERE, OUT, MODELS, EPS, require, read_json, sha, threshold
from evaluate import inputs, auc, cut_for_roc, pct, family
from decision import split_ids, fold_array, fit_scales, apply
from stress_inputs import X, T

SELF = yaml.safe_load((HERE / "self_reference.yaml").read_text("utf8"))
METHODS = SELF["controls"]
BASE = SELF["stress_baselines"]


def fitted(scores, adapt):
    v = {k: np.sort(scores[k][adapt]) for k in [*SELF["components"], "original", "contrast"]}
    units = {k: np.quantile(z, SELF["quantile"]) for k, z in v.items()}
    return v, units


def compute(scores, index, units, methods=METHODS):
    sorted_data, unit = units
    s = {k: scores[k][index] for k in [*sorted_data, "flip", "overlap"]}
    scaled = {k: s[k] / max(unit[k], EPS) for k in [*SELF["components"], "original"]}
    cont = {k: np.maximum.reduce([scaled[z] for z in cols]) for k, cols in SELF["pairs"].items()}
    primary = cont["deep_and_output"]
    # Disagreeing predictions can be benign near a class boundary. Test a strict
    # control in which all four shifted decisions differ from the unshifted one
    # AND the winner at their averaged logits also changes.
    weak, majority, allfour = [(s["flip"] >= f) & (s["overlap"] > 0) for f in SELF["votes"]]

    def priority(score, mask):
        # Monotone within each stratum; one threshold controls the combined false alarms.
        return mask.astype(float) + score / (1 + score)

    def surprisal(k):
        z = sorted_data[k]
        return -np.log((1 + len(z) - np.searchsorted(z, s[k], side="left")) / (1 + len(z)))

    full = priority(primary, allfour)
    cont.update(
        self_consensus=full,
        self_any=priority(primary, weak),
        self_majority=priority(primary, majority),
        self_plus_bank=priority(np.maximum(primary, scaled["original"]), allfour),
        self_no_bank=priority(primary, s["overlap"] > 0),
        self_scaled=priority(cont["deep_and_scaled"], allfour),
        self_deep_only=priority(scaled["view_late"], allfour),
        self_output_only=priority(scaled["centered"], allfour),
        self_spread=priority(cont["deep_and_spread"], allfour),
        self_cdf=np.maximum.reduce([surprisal(k) for k in ("centered", "view_late", "contrast")]),
    )
    return {k: cont[k] for k in methods}


def calibrate(scores, parts):
    params = []
    cuts = []
    for f in range(3):
        unit = fitted(scores, parts[(f + 2) % 3])
        params.append(unit)
        ca = compute(scores, parts[(f + 1) % 3], unit)
        cuts.append({k: threshold(z) for k, z in ca.items()})
    return params, cuts


def infer(scores, fold, params, cuts, methods=METHODS):
    values = {k: np.empty(len(fold)) for k in methods}
    flags = {k: np.zeros(len(fold), bool) for k in methods}
    for f in range(3):
        ix = np.flatnonzero(fold == f)
        z = compute(scores, ix, params[f], methods)
        for k, q in z.items():
            values[k][ix] = q
            flags[k][ix] = q > cuts[f][k]
    return values, flags


def assemble(scores, ids, parts, n, methods=METHODS):
    ff = fold_array(n, parts)[ids]
    params, cuts = calibrate(scores, parts)
    base_params, base_cuts = fit_scales(scores, parts, BASE)
    val, flags = infer(scores, ff, params, cuts, methods)
    base, marks = apply(scores, BASE, ff, base_params, base_cuts)
    return {**base, **val}, {**marks, **flags}, (params, cuts, base_params, base_cuts)


def measures(name, bundle, seed=None):
    ev, scores, info, ids, roles, ok, success = bundle
    parts = split_ids(ev["scene"], seed)
    methods = SELF["repeat"] if seed is not None else METHODS
    z, flags, cal = assemble(scores, ids, parts, len(ok), methods)
    if seed is None:
        np.savez(OUT / f"{name}_self.npz", **z, **{k + "_flag": v for k, v in flags.items()})
        for k in BASE:
            with np.load(OUT / f"{name}_combined.npz") as prior:
                require(
                    np.allclose(z[k], prior[k]) and np.array_equal(flags[k], prior[k + "_flag"]), k
                )
        pd.DataFrame(
            [{**{f"q_{k}": v for k, v in p[1].items()}, **cut} for p, cut in zip(cal[0], cal[1])]
        ).to_csv(OUT / f"{name}_self_cuts.csv", index=False)
    count = []
    for role, j in roles.items():
        if role == "normal":
            continue
        hit = success[j]
        i = ids[j]
        wrong = ~ok[i]
        for key, s in z.items():
            if seed is not None and key not in methods:
                continue
            tp = flags[key][j][hit]
            fp = flags[key][i]
            ref = flags["original"][j][hit]
            row = dict(
                model=name,
                method=key,
                attack=role,
                group=family(role),
                seed=seed,
                n=len(i),
                fp=fp.sum(),
                wrong=wrong.sum(),
                wrong_fp=fp[wrong].sum(),
                fpr=pct(fp),
                fpr_wrong=pct(fp[wrong]),
                fpr_right=pct(fp[~wrong]),
                pos=hit.sum(),
                tp=tp.sum(),
                tpr=pct(tp),
                tpr_all=pct(flags[key][j]),
                gained=(~ref & tp).sum(),
                lost=(ref & ~tp).sum(),
                recovered=(flags["original"][i] & wrong & ~fp).sum(),
                new_wrong=(~flags["original"][i] & wrong & fp).sum(),
            )
            if seed is None:
                neg = s[i]
                pos = s[j][hit]
                t = cut_for_roc(neg)
                row.update(
                    auc=auc(neg, pos),
                    auc_wrong=auc(neg[wrong], pos),
                    auc_all=auc(neg, s[j]),
                    tpr5=pct(pos > t),
                    fpr5=pct(neg > t),
                    fpr5_wrong=pct(neg[wrong] > t),
                )
            count.append(row)
    return count


def stress(name, bundle):
    ev, scores, info, ids, roles, ok, success = bundle
    parts = split_ids(ev["scene"])
    ff = fold_array(len(ok), parts)
    z, flags, (param, cut, bp, bc) = assemble(scores, ids, parts, len(ok))
    records = []
    details = []
    external = read_json(OUT / "unseen_serials.json")
    expected = [
        "external",
        *T["conditions"],
        *[f"transfer_{a}" for a in T["transfer_budgets"]],
        *[f"{a}_{b}" for a in T["postprocess"] for b in T["primary_archives"]],
    ]
    for tag in expected:
        p = OUT / "controls" / name / f"{tag}.npz"
        require(sha(p) == read_json(p.with_suffix(".json"))["sha256"], tag)
        ds = dict(np.load(p))
        i = ds["ids"]
        if tag == "external":
            f = np.array([r["fold"] for r in external])
            truth = np.array([r["idx"] for r in external])
        else:
            f = ff[i]
            truth = ev["label"][i]
        mis = ds["pred"] != truth
        vals, predict = infer(ds, f, param, cut)
        base, marks = apply(ds, BASE, f, bp, bc)
        for key, pred in {**predict, **marks}.items():
            entry = dict(
                model=name,
                condition=tag,
                method=key,
                n=len(i),
                alarm=pct(pred),
                n_alarm=pred.sum(),
                wrong=mis.sum(),
                alarm_wrong=pct(pred[mis]),
                alarm_right=pct(pred[~mis]),
            )
            if tag == "external":
                sn = np.array([r["serial"] for r in external])
                for serial in np.unique(sn):
                    use = sn == serial
                    details.append(
                        dict(
                            model=name,
                            serial=serial,
                            method=key,
                            n=use.sum(),
                            fp=pred[use].sum(),
                            fpr=pct(pred[use]),
                            fpr_wrong=pct(pred[use & mis]),
                            fpr_right=pct(pred[use & ~mis]),
                            acc=pct(~mis[use]),
                        )
                    )
            if tag.startswith(("transfer_", "uint8_", "reflect_shift_")):
                hit = ok[i] & mis
                val = vals[key] if key in vals else base[key]
                entry.update(
                    pos=hit.sum(),
                    success_rate=pct(mis[ok[i]]),
                    tp=pred[hit].sum(),
                    bypass=pct((mis & ~pred)[ok[i]]),
                    tpr=pct(pred[hit]),
                    auc=auc(z[key][i], val[hit]) if hit.any() else np.nan,
                )
                if not tag.startswith("transfer_"):
                    role = next(r for r in T["primary_archives"] if tag.endswith("_" + r))
                    a = roles[role]
                    joint = success[a] & hit
                    entry.update(
                        shared=joint.sum(), before=pct(flags[key][a][joint]), after=pct(pred[joint])
                    )
            records.append(entry)
    return records, details


if __name__ == "__main__":
    rows = []
    repeat = []
    for key in MODELS:
        bundle = inputs(key)
        if "--stress" in sys.argv:
            data, ext = stress(key, bundle)
            rows.extend(data)
            repeat.extend(ext)
        else:
            rows.extend(measures(key, bundle))
            for seed in range(X["initial_seed"], X["initial_seed"] + X["repeats"]):
                repeat.extend(measures(key, bundle, seed))
        print(key, flush=True)
    if "--stress" in sys.argv:
        a = pd.DataFrame(rows)
        a.to_csv(OUT / "self_controls.csv", index=False)
        pd.DataFrame(repeat).to_csv(OUT / "self_vehicles.csv", index=False)
        a.groupby(["condition", "method"])[
            [
                "alarm",
                "alarm_wrong",
                "alarm_right",
                "tpr",
                "bypass",
                "auc",
                "success_rate",
                "before",
                "after",
            ]
        ].mean().to_csv(OUT / "self_controls_summary.csv")
    else:
        q = pd.DataFrame(rows)
        q.to_csv(OUT / "self.csv", index=False)
        pd.DataFrame(repeat).to_csv(OUT / "self_repeat.csv", index=False)
        c = ["auc", "tpr5", "tpr", "fpr", "fpr_wrong", "tpr_all", "auc_all", "auc_wrong"]
        z = q.groupby(["group", "method"])[c].mean()
        z.to_csv(OUT / "self_summary.csv")
        q.groupby(["group", "model", "method"])[c].mean().to_csv(OUT / "self_by_model.csv")
        q.groupby(["attack", "method"])[c].mean().to_csv(OUT / "self_by_attack.csv")
        print(
            z.tpr.unstack(0)
            .join(z.loc["primary"][["fpr", "fpr_wrong", "auc"]])
            .round(3)
            .to_string()
        )
