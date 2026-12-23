"""Diagnose 180-degree ambiguities without using class labels at inference."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from common import S, CFG, OUT, MODELS, PLAN, require, sha, read_json, circular, split, threshold
from decision import fold_array
from evaluate import inputs, family, pct, auc, cut_for_roc
from evidence import Library
from signals import inputs as load_views

RULE = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text("utf8"))
TOL = RULE["tolerance"]
HALF = RULE["offset"]
RIGHT = RULE["control"]


def directed(mode, like, provided):
    require(like.shape[1] * CFG["grid"] == 2 * HALF, "azimuth bins")
    half = like.shape[1] // 2
    a, b = like[:, :half], like[:, half:]
    best = (a + b).argmax(1)
    rows = np.arange(len(best))
    first = best * CFG["grid"] + (b[rows, best] > a[rows, best]) * HALF
    orient = (first + HALF * (circular(first, provided) > RIGHT)) % 360
    return first, orient


def compare(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    _, bank, _, _, m, x, z, order, az, views = load_views(name)
    file = OUT / f"{name}_external_features.npz"
    note = read_json(file.with_suffix(".json"))
    require(
        sha(file) == note["sha256"] and note["checkpoint"] == PLAN["models"][name]["checkpoint"],
        file,
    )
    require(
        sha(OUT / "unseen_serials.json") == RULE["unseen"] == note["external"], "external order"
    )
    meta = read_json(OUT / "unseen_serials.json")
    ext = dict(np.load(file))
    orig = OUT / "controls" / name / "external.npz"
    require(sha(orig) == note["probe"], "external control")
    old = dict(np.load(orig))
    ext_fold = np.array([r["fold"] for r in meta])
    ext_label = np.array([r["idx"] for r in meta])
    ext_ser = np.array([r["serial"] for r in meta])
    parts = split(ev["scene"])
    n = len(ok)
    lib = Library(bank, views["ref"])
    all_x = [np.vstack([a[m:], ext[f"x{i}"]]) for i, a in enumerate(x)]
    extra = np.argsort(-ext["logits"], axis=1, kind="stable")
    predicted = np.vstack([order[m:], extra])[:, : RULE["centers"]]
    theta = np.r_[az[m:], [r["az"] for r in meta]]
    angle = np.r_[info["mode"], old["mode"]]
    # Reproduce the noise drawn in the earlier 30-degree experiment exactly.
    rng = np.random.default_rng(S["jitter_seed"])
    noise = rng.normal(size=m + n)[m:][ids]
    supplied = (theta + RULE["external_sigma"] * np.r_[noise, rng.normal(size=len(meta))]) % 360
    like = lib.angle_estimate(views["shape"])[1][m:]
    likex = lib.angle_estimate(ext["layout"])[1]
    like = np.vstack([like, likex])
    require(np.mean(like.argmax(1) * CFG["grid"] == angle) > 0.999, "angle replay")
    axis, orient = directed(angle, like, supplied)

    def at(t):
        return lib.score(all_x, predicted, t)["original"].min(1)

    est = np.r_[s["estimated"], old["estimated"]]
    known = np.r_[s["original"], old["original"]]
    require(np.allclose(at(angle), est, atol=1e-5), "estimate replay")
    require(np.allclose(at(theta), known, atol=1e-5), "provided replay")
    reverse = at(angle + HALF)
    axis0 = at(axis)
    axis1 = at(axis + HALF)
    results = dict(
        original=known,
        estimated=est,
        reverse=reverse,
        either=np.minimum(est, reverse),
        orthogonal=np.minimum(est, at(angle + RIGHT)),
        oracle_either=np.minimum(known, at(theta + HALF)),
        axis=np.minimum(axis0, axis1),
        axis_single=axis0,
        axis_control=np.minimum(axis0, at(axis + RIGHT)),
        supplied=at(supplied),
        axis_plus_supplied=np.where(axis == orient, axis0, axis1),
    )
    require(set(results) == set(RULE["rules"]), "roster")
    require(
        np.allclose(results["supplied"][: len(ids)], s[f'jitter{RULE["external_sigma"]}']),
        "noise replay",
    )
    folds = np.r_[fold_array(n, parts)[ids], ext_fold]
    cuts = {
        k: np.array([threshold(q[parts[(f + 1) % 3]]) for f in range(3)])
        for k, q in results.items()
    }
    flags = {k: q > cuts[k][folds] for k, q in results.items()}
    diff = circular(theta, angle)
    angular = dict(
        full=diff,
        axis=np.minimum(circular(theta, axis), circular(theta, axis + HALF)),
        axis_single=circular(theta, axis),
        supplied=circular(theta, supplied),
        axis_plus_supplied=circular(theta, orient),
    )
    stats = []
    clean = []
    angles = []
    external = np.arange(len(ids), len(theta))
    for role, j in list(roles.items()) + [("external", None)]:
        if role == "external":
            idx = external
        else:
            idx = np.arange(j.start, j.stop)
            if role != "normal":
                idx = idx[success[j]]
        for key, a in angular.items():
            d = a[idx]
            angles.append(
                dict(
                    model=name,
                    condition=role,
                    method=key,
                    n=len(d),
                    median=np.median(d),
                    p90=np.quantile(d, 0.9),
                    within=(d <= TOL).sum(),
                    within_pct=pct(d <= TOL),
                    reversed=(d >= HALF - TOL).sum(),
                )
            )
        for k, q in results.items():
            if role in ("normal", "external"):
                mis = ~ok if role == "normal" else ext_label != extra[:, 0]
                e = diff[idx]
                masks = {
                    "all": np.ones(len(idx), bool),
                    "within": e <= TOL,
                    "reverse": e >= HALF - TOL,
                    "middle": (e > TOL) & (e < HALF - TOL),
                    "wrong": mis,
                    "correct": ~mis,
                }
                if role == "external":
                    masks.update({"serial_" + tag: ext_ser == tag for tag in np.unique(ext_ser)})
                for label, mask in masks.items():
                    ix = idx[mask]
                    fp = flags[k][ix]
                    clean.append(
                        dict(
                            model=name,
                            condition=role,
                            method=k,
                            subset=label,
                            n=len(ix),
                            fp=fp.sum(),
                            fpr=pct(fp),
                            rescued=(~fp & flags["estimated"][ix]).sum(),
                            new=(fp & ~flags["estimated"][ix]).sum(),
                            mis=mis[mask].sum(),
                        )
                    )
            else:
                origids = ids[j]
                alert = flags[k][idx]
                neg = q[origids]
                pos = q[idx]
                stats.append(
                    dict(
                        model=name,
                        condition=role,
                        group=family(role),
                        method=k,
                        pos=len(idx),
                        tp=alert.sum(),
                        tpr=pct(alert),
                        auc=auc(neg, pos),
                        tpr5=pct(pos > cut_for_roc(neg)),
                        fpr=pct(flags[k][origids]),
                        fpr_wrong=pct(flags[k][origids][~ok[origids]]),
                        gained=(alert & ~flags["estimated"][idx]).sum(),
                        lost=(~alert & flags["estimated"][idx]).sum(),
                    )
                )
    for tag, rows in [("axis", stats), ("axis_clean", clean), ("axis_error", angles)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}_{tag}.csv", index=False)
    np.savez(
        OUT / f"{name}_axis.npz",
        axis_angle=axis,
        estimated_angle=angle,
        supplied_angle=supplied,
        oriented_angle=orient,
        angle=theta,
        fold=folds,
        **results,
        **{k + "_flag": v for k, v in flags.items()},
    )
    print(name, "axis and direction checks passed", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for m in sys.argv[1:] or MODELS:
            compare(m)
    if all((OUT / f"{m}_axis.csv").exists() for m in MODELS):
        for tag in ("axis", "axis_clean", "axis_error"):
            q = pd.concat([pd.read_csv(OUT / f"{m}_{tag}.csv") for m in MODELS], ignore_index=True)
            q.to_csv(OUT / f"{tag}.csv", index=False)
            groups = {
                "axis": ["group", "method"],
                "axis_clean": ["condition", "subset", "method"],
                "axis_error": ["condition", "method"],
            }[tag]
            r = q.groupby(groups).mean(numeric_only=True)
            r.to_csv(OUT / f"{tag}_summary.csv")
            if tag == "axis":
                print(r.tpr.unstack(0).round(3).to_string())
            if tag == "axis_clean":
                print(
                    r.loc["external"]
                    .fpr.unstack(0)[["all", "within", "reverse", "wrong"]]
                    .round(3)
                    .to_string()
                )
