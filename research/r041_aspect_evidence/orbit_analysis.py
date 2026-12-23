"""Assess sensitivity to a one-pixel displacement before the detector is called."""

import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import (
    MODELS,
    OUT,
    P,
    CFG,
    require,
    sha,
    read_json,
    circular,
    split,
    threshold,
    verified,
)
from decision import fold_array
from evidence import grid, by_key
from geometry import locals_for_grid
from self_reference import SELF
from evaluate import inputs, pct, auc, cut_for_roc, family
from orbit import OPTIONS, score, scale


def filtered_energy(delta, candidates, az, table):
    keys = candidates * (360 // CFG["grid"]) + grid(az)[:, None]
    residual = np.empty_like(keys, dtype=float)
    for key, (i, j) in by_key(keys):
        _, v, rho = table[key][2]
        q = delta[i].astype(float)
        residual[i, j] = np.mean(q * q, 1) - ((q @ v.T) ** 2 @ rho) / q.shape[1]
    return residual.min(1)


def read(name, tag, table, info, roles, ev, ids):
    f = OUT / "orbit" / name / f"{tag}.npz"
    require(sha(f) == read_json(f.with_suffix(".json"))["sha256"], f)
    z = dict(np.load(f))
    if tag in roles:
        j = roles[tag]
        require(np.array_equal(z["original"], info["order"][j, 0]), "class replay")
        candidates = info["order"][j, :2]
        z["pose_discount"] = filtered_energy(z["delta"], candidates, ev["az"][ids[j]], table)
        z["estimated_discount"] = filtered_energy(z["delta"], candidates, info["mode"][j], table)
    return z


def audit(name):
    ev, baseline, info, ids, roles, ok, success = inputs(name)
    src, bank, _, keep, _ = verified(name)
    table, _ = locals_for_grid(bank, src["train_scene"][keep])
    n = len(ok)
    parts = split(ev["scene"])
    folds = fold_array(n, parts)
    methods = OPTIONS["central_scores"]
    normal = read(name, "normal", table, info, roles, ev, ids)
    full = dict(np.load(OUT / f"{name}_self.npz"))
    params = []
    cuts = []
    for f in range(3):
        fit = parts[(f + 2) % 3]
        ca = parts[(f + 1) % 3]
        unit = scale(normal, fit, SELF["quantile"])
        params.append(unit)
        scores = score(normal, ca, unit)
        cuts.append({k: threshold(z) for k, z in scores.items()})

    def predict(data, fold, subset):
        values = {k: np.empty(len(fold)) for k in subset}
        flags = {k: np.zeros(len(fold), bool) for k in subset}
        for f in range(3):
            ix = np.flatnonzero(fold == f)
            batch = score(data, ix, params[f], subset)
            for k, q in batch.items():
                values[k][ix] = q
                flags[k][ix] = q > cuts[f][k]
        return values, flags

    neg, negflags = predict(normal, folds, methods)
    check = []
    rows = []
    extra = []

    def compare(tag, z, flag, idx):
        err = np.abs(z["standard"] - full["self_consensus"][idx])
        count = np.sum(flag["standard"] != full["self_consensus_flag"][idx])
        require(err.max() < 1e-4 and count <= 1, "recalculation mismatch")
        check.append(dict(model=name, tag=tag, max_error=err.max(), changed=count, n=len(err)))

    compare("normal", neg, negflags, roles["normal"])
    saved = {}
    for tag, j in roles.items():
        if tag == "normal":
            continue
        i = ids[j]
        mask = success[j]
        data = read(name, tag, table, info, roles, ev, ids)
        z, flags = predict(data, folds[i], methods)
        saved[tag] = flags
        compare(tag, z, flags, j)
        for key in methods:
            fp = negflags[key][i]
            det = flags[key][mask]
            pos = z[key][mask]
            ref = flags["standard"][mask]
            rows.append(
                dict(
                    model=name,
                    condition=tag,
                    group=family(tag),
                    method=key,
                    pos=len(pos),
                    fpr=pct(fp),
                    fpr_wrong=pct(fp[~ok[i]]),
                    auc=auc(neg[key][i], pos),
                    tpr=pct(det),
                    tpr5=pct(pos > cut_for_roc(neg[key][i])),
                    gained=(det & ~ref).sum(),
                    lost=(~det & ref).sum(),
                )
            )
    ext = read_json(OUT / "unseen_serials.json")
    subset = [k for k in methods if not k.endswith("discount")]
    for tag in [k for k in OPTIONS["variants"] if k != "reflect_shift"] + [
        "reflect_shift_" + t for t in OPTIONS["shift_archive"]
    ]:
        data = read(name, tag, table, info, roles, ev, ids)
        old = dict(np.load(OUT / "controls" / name / f"{tag}.npz"))
        require(np.array_equal(old["pred"], data["original"]), "preprocessing and class replay")
        i = old["ids"]
        if tag == "external":
            fold = np.array([x["fold"] for x in ext])
            y = np.array([x["idx"] for x in ext])
        else:
            fold = folds[i]
            y = ev["label"][i]
        values, flags = predict(data, fold, subset)
        mis = data["original"] != y
        for key in subset:
            det = flags[key]
            row = dict(
                model=name,
                condition=tag,
                method=key,
                n=len(i),
                alarm=pct(det),
                wrong=mis.sum(),
                alert_wrong=pct(det[mis]),
                alert_correct=pct(det[~mis]),
            )
            if tag.startswith("reflect_shift_"):
                raw = tag.removeprefix("reflect_shift_")
                j = roles[raw]
                require(np.array_equal(ids[j], i), "original ids")
                mask = mis & ok[i]
                overlap = mask & success[j]
                row.update(
                    pos=mask.sum(),
                    tpr=pct(det[mask]),
                    tp=det[mask].sum(),
                    survival=pct(mask[success[j]]),
                    shared=overlap.sum(),
                    before=pct(saved[raw][key][overlap]),
                    after=pct(det[overlap]),
                    bypass=pct((mis & ~det)[ok[i]]),
                )
            extra.append(row)
    for tag, items in [("orbit", rows), ("orbit_controls", extra), ("orbit_replay", check)]:
        pd.DataFrame(items).to_csv(OUT / f"{name}_{tag}.csv", index=False)
    print(name, "verified", sum(row["n"] for row in check), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in sys.argv[1:] or MODELS:
            audit(name)
    if all((OUT / f"{key}_orbit.csv").exists() for key in MODELS):
        for tag in ["orbit", "orbit_controls", "orbit_replay"]:
            q = pd.concat(
                [pd.read_csv(OUT / f"{key}_{tag}.csv") for key in MODELS], ignore_index=True
            )
            q.to_csv(OUT / f"{tag}.csv", index=False)
            if tag != "orbit_replay":
                z = q.groupby(["group" if tag == "orbit" else "condition", "method"]).mean(
                    numeric_only=True
                )
                z.to_csv(OUT / f"{tag}_summary.csv")
                print(z.tpr.unstack(0).round(2).to_string())
