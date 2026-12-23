"""Evaluation with three disjoint scene roles for scale, threshold and test."""

from collections import defaultdict
import sys
import numpy as np
import pandas as pd
from common import P, CFG, OUT, EPS, MODELS, require, sha, split, threshold, read_json, circular
from stress_inputs import X, T
from evaluate import inputs, family, cut_for_roc, auc, pct


def pairs():
    return {
        **{"union": ("original", "centered"), "union_est": ("estimated", "centered")},
        **{f"union_{k}": ("original", k) for k in X["alt_response"]},
    }


def split_ids(scene, seed=None):
    if seed is None:
        return split(scene)
    seq = np.random.default_rng(seed).permutation(np.unique(scene))
    return [np.flatnonzero(np.isin(scene, g)) for g in np.array_split(seq, CFG["folds"])]


def fit_scales(scores, parts, methods):
    scales = []
    cuts = []
    for fold, te in enumerate(parts):
        adapt, cal = parts[(fold + 2) % 3], parts[(fold + 1) % 3]
        require(not (set(te) & set(adapt) or set(te) & set(cal) or set(cal) & set(adapt)), "roles")
        unit = {
            k: np.quantile(scores[k][adapt], X["cal_scale"]) for k in set(sum(pairs().values(), ()))
        }
        scales.append(unit)
        cuts.append({k: threshold(combine(scores, k, unit, cal)) for k in methods})
    return scales, cuts


def combine(scores, k, unit, idx):
    if k not in pairs():
        return scores[k][idx]
    a, b = pairs()[k]
    return np.maximum(scores[a][idx] / max(unit[a], EPS), scores[b][idx] / max(unit[b], EPS))


def fold_array(n, parts):
    ff = np.full(n, -1, int)
    for f, idx in enumerate(parts):
        ff[idx] = f
    require(ff.min() >= 0, "complete assignment")
    return ff


def apply(scores, methods, fold, scales, cuts):
    out = {k: np.empty(len(fold)) for k in methods}
    flags = {k: np.zeros(len(fold), bool) for k in methods}
    for f in range(len(scales)):
        j = np.flatnonzero(fold == f)
        for k in methods:
            z = combine(scores, k, scales[f], j)
            out[k][j] = z
            flags[k][j] = z > cuts[f][k]
    return out, flags


def ordinary(name, bundle, methods, seed=None, save=False):
    ev, scores, info, ids, roles, ok, success = bundle
    parts = split_ids(ev["scene"], seed)
    ff = fold_array(len(ok), parts)
    scales, cuts = fit_scales(scores, parts, methods)
    out, flags = apply(scores, methods, ff[ids], scales, cuts)
    base = "original"
    if save:
        np.savez(OUT / f"{name}_combined.npz", **out, **{k + "_flag": v for k, v in flags.items()})
        pd.DataFrame(
            [
                {**{f"scale_{k}": v for k, v in unit.items()}, **cut}
                for unit, cut in zip(scales, cuts)
            ]
        ).to_csv(OUT / f"{name}_folds.csv", index=False)
    rows = []
    for role, j in roles.items():
        if role == "normal":
            continue
        mask = success[j]
        i = ids[j]
        wrong = ~ok[i]
        for k, z in out.items():
            neg = z[i]
            pos = z[j][mask]
            fp = flags[k][i]
            tp = flags[k][j][mask]
            ref = flags[base][j][mask]
            tr = flags["centered"][j][mask]
            row = dict(
                model=name,
                attack=role,
                group=family(role),
                method=k,
                fpr=pct(fp),
                fpr_wrong=pct(fp[wrong]),
                fpr_correct=pct(fp[~wrong]),
                tpr=pct(tp),
                n=len(i),
                fp=fp.sum(),
                n_wrong=wrong.sum(),
                wrong_fp=fp[wrong].sum(),
                tp=tp.sum(),
                pos=mask.sum(),
                gained=(~ref & tp).sum(),
                lost=(ref & ~tp).sum(),
                gained_center=(~tr & tp).sum(),
                lost_center=(tr & ~tp).sum(),
                tpr_all=pct(flags[k][j]),
            )
            if seed is None:
                t = cut_for_roc(neg)
                nfp = neg > t
                posflags = pos > t
                base5 = out[base][j][mask] > cut_for_roc(out[base][i])
                fold_aucs = []
                for f in range(len(parts)):
                    select = ff[i] == f
                    fold_aucs.append(auc(neg[select], z[j][mask & select]))
                row.update(
                    auc=auc(neg, pos),
                    auc_fold=np.mean(fold_aucs),
                    auc_wrong=auc(neg[wrong], pos),
                    tpr5=pct(posflags),
                    fpr5=pct(nfp),
                    wrong_fpr5=pct(nfp[wrong]),
                    roc_gain=(~base5 & posflags).sum(),
                    roc_loss=(base5 & ~posflags).sum(),
                    auc_all=auc(neg, z[j]),
                )
            else:
                row["seed"] = seed
            rows.append(row)
    return rows


def robustness(name, bundle, methods):
    ev, scores, info, ids, roles, ok, success = bundle
    parts = split_ids(ev["scene"])
    ff = fold_array(len(ok), parts)
    scales, cuts = fit_scales(scores, parts, methods)
    orig, flags = apply(scores, methods, ff[ids], scales, cuts)
    external = read_json(OUT / "unseen_serials.json")
    alltags = [
        "external",
        *T["conditions"],
        *[f"transfer_{a}" for a in T["transfer_budgets"]],
        *[f"{p}_{r}" for p in T["postprocess"] for r in T["primary_archives"]],
    ]
    rows = []
    serials = []
    for tag in alltags:
        path = OUT / "controls" / name / f"{tag}.npz"
        require(sha(path) == read_json(path.with_suffix(".json"))["sha256"], tag)
        v = dict(np.load(path))
        i = v["ids"]
        if tag == "external":
            fold = np.array([r["fold"] for r in external])
            label = np.array([r["idx"] for r in external])
        else:
            fold = ff[i]
            label = ev["label"][i]
        pred = v["pred"]
        mis = pred != label
        z, det = apply(v, methods, fold, scales, cuts)
        for key in methods:
            alert = det[key]
            row = dict(
                model=name,
                condition=tag,
                method=key,
                n=len(i),
                fp_or_tp_all=alert.sum(),
                wrong=mis.sum(),
                error_rate=pct(mis),
                alert=pct(alert),
                alert_correct=pct(alert[~mis]),
                alert_wrong=pct(alert[mis]),
            )
            if tag == "external":
                serial = np.array([r["serial"] for r in external])
                for identity in np.unique(serial):
                    hit = serial == identity
                    serials.append(
                        dict(
                            model=name,
                            serial=identity,
                            label=label[hit][0],
                            method=key,
                            n=hit.sum(),
                            error=pct(mis[hit]),
                            fp=alert[hit].sum(),
                            fpr=pct(alert[hit]),
                            fpr_wrong=pct(alert[hit & mis]),
                            fpr_right=pct(alert[hit & ~mis]),
                        )
                    )
            else:
                row.update(
                    changed=pct(pred != ev["predictions"][0, i]),
                    l2=np.median(v["l2"]),
                    linf=np.median(v["linf"]),
                )
                if tag.startswith(("transfer_", "uint8_", "reflect_shift_")):
                    mask = ok[i] & mis
                    row.update(
                        successes=mask.sum(),
                        initially_correct=ok[i].sum(),
                        success_rate=pct(mis[ok[i]]),
                        tpr=pct(alert[mask]),
                        bypass=pct((mis & ~alert)[ok[i]]),
                        auc=auc(orig[key][i], z[key][mask]) if mask.any() else np.nan,
                    )
                    if not tag.startswith("transfer_"):
                        role = next(r for r in T["primary_archives"] if tag.endswith("_" + r))
                        prior = success[roles[role]]
                        require(np.array_equal(i, ids[roles[role]]), "same originals")
                        shared = mask & prior
                        row.update(
                            persist=pct(mask[prior]),
                            shared=shared.sum(),
                            tpr_prior=pct(flags[key][roles[role]][shared]),
                            tpr_shared=pct(alert[shared]),
                        )
            rows.append(row)
    return rows, serials


def save_table(data, file, keys, cols):
    tab = data.groupby(keys)[cols].mean()
    tab.to_csv(OUT / file)
    return tab


if __name__ == "__main__":
    collect = []
    repeats = []
    controls = []
    vehicles = []
    methods = [
        *X["diagnostic_pairs"],
        *[k for k in pairs() if k not in X["diagnostic_pairs"]],
        "view_late",
        "view_early",
        "view_middle",
        "view_logits",
        "ratio_centered",
        "normalized",
        "coherent_geo",
        "scaled_angular_geo",
        "neighbor_spread",
        "view_spread",
    ]
    for name in MODELS:
        b = inputs(name)
        if "--stress" in sys.argv:
            a, h = robustness(
                name, b, [k for k in methods if k not in ["distance", "conditional", "joint"]]
            )
            controls.extend(a)
            vehicles.extend(h)
        else:
            collect.extend(ordinary(name, b, methods, save=True))
            for seed in range(X["initial_seed"], X["initial_seed"] + X["repeats"]):
                repeats.extend(
                    ordinary(
                        name,
                        b,
                        [
                            "original",
                            "centered",
                            "union",
                            "union_est",
                            "estimated",
                            "coherent",
                            "scaled_angular",
                            "view_late",
                        ],
                        seed,
                    )
                )
        print(name, flush=True)
    if controls:
        a = pd.DataFrame(controls)
        a.to_csv(OUT / "controls.csv", index=False)
        pd.DataFrame(vehicles).to_csv(OUT / "vehicles.csv", index=False)
        save_table(
            a,
            "controls_summary.csv",
            ["condition", "method"],
            [
                "alert",
                "error_rate",
                "alert_wrong",
                "alert_correct",
                "success_rate",
                "tpr",
                "bypass",
                "auc",
                "persist",
                "tpr_prior",
                "tpr_shared",
            ],
        )
    if collect:
        q = pd.DataFrame(collect)
        q.to_csv(OUT / "combined.csv", index=False)
        pd.DataFrame(repeats).to_csv(OUT / "repeats.csv", index=False)
        cols = [
            "auc",
            "auc_wrong",
            "fpr",
            "fpr_wrong",
            "tpr",
            "tpr5",
            "tpr_all",
            "auc_all",
            "auc_fold",
        ]
        tab = save_table(q, "combined_summary.csv", ["group", "method"], cols)
        save_table(q, "combined_by_model.csv", ["group", "model", "method"], cols)
        save_table(q, "combined_by_attack.csv", ["attack", "method"], cols)
        print(tab.loc["primary"].round(4).to_string())
