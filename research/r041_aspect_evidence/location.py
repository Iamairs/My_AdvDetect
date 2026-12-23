"""Test a spatial prediction implied by the four-point symmetric difference."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.covariance import oas
from threadpoolctl import threadpool_limits
from common import OUT, MODELS, P, require, read_json, sha, split, threshold
from decision import fold_array
from evaluate import inputs, pct, auc, family, cut_for_roc
from orbit import CENTERS, OPTIONS

RULE = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text("utf8"))
EPS = RULE["floor"]
KEYS = RULE["analyses"]
POSITIONS = np.asarray(RULE["displacements"])
require(POSITIONS.tolist() == [list(k) for k in CENTERS], "offsets")
# One anomalous displacement contributes b to its own difference, -b/k at adjacent sites.
ADJACENT = abs(POSITIONS[:, None, :] - POSITIONS[None, :, :]).sum(2) == 1
IDENTITY = np.eye(len(POSITIONS))
COUNT = len(POSITIONS) - 1
PATTERN = IDENTITY + ADJACENT / (COUNT**2)


def load(name, tag):
    file = OUT / "orbit" / name / f"{tag}.npz"
    require(sha(file) == read_json(file.with_suffix(".json"))["sha256"], file)
    with np.load(file) as a:
        return {k: a[k] for k in ("original", "flips", "deep", "output")}


def fit(x):
    require(RULE["covariance"] == "oas", "estimator")
    cov, shrink = oas(x)
    cov = cov + EPS * np.eye(len(cov))
    precision = np.linalg.inv(cov)
    diagonal = np.diag(1 / np.diag(cov))

    def normalized(matrix, template):
        w = matrix @ template
        return w / np.sqrt(np.maximum(np.sum(template * w, axis=0), EPS))

    # The peak-only version is the one-hot template, without a background covariance.
    w = dict(
        zscan=normalized(diagonal, IDENTITY),
        matched=normalized(precision, PATTERN),
        diagonal=normalized(diagonal, PATTERN),
        isolated=normalized(precision, IDENTITY),
        uniform=normalized(precision, np.ones_like(IDENTITY)),
    )
    return x.mean(0), w, shrink


def fit_channels(d, fit_ids):
    out = []
    for key in ("deep", "output"):
        x = d[key][fit_ids]
        unit = np.quantile(x[:, 0], RULE["scale"])
        a = fit(x / unit)
        b = fit(np.sqrt(x / unit))
        out.append((key, unit, a, b))
    return out


def continuous(d, who, book):
    # Preserve all continuous rankings before adding one common conflict tier.
    together = {}
    for key, unit, (mu, w, _), (rootmean, rootw, _) in book:
        x = d[key][who] / unit
        candidate = {k: (x - mu) @ v for k, v in w.items()}
        candidate["plain"] = x[:, :1]
        candidate["scan"] = x
        candidate["curvature"] = (np.sqrt(x) - rootmean) @ rootw["matched"]
        candidate["studentized"] = x / (np.median(x, axis=1, keepdims=True) + EPS)
        for tag, a in candidate.items():
            together[tag] = a if tag not in together else np.maximum(together[tag], a)
    require(set(together) == set(KEYS), "control list")
    return together


def scoring(d, index, book):
    vote = d["flips"][index, 0].astype(float) if RULE["use_center_conflict"] else 0
    q = continuous(d, index, book)
    values = {}
    locations = {}
    for k, stat in q.items():
        z = stat.max(1)
        if k in ["plain", "scan"]:
            u = z / (1 + z)
        else:
            u = 0.5 + np.arctan(z) / np.pi
        values[k] = u + vote
        locations[k] = stat.argmax(1)
    return values, locations


def run(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    parts = split(ev["scene"])
    fold = fold_array(len(ok), parts)
    clean = load(name, "normal")
    books = []
    cuts = []
    for f in range(3):
        book = fit_channels(clean, parts[(f + 2) % 3])
        values, _ = scoring(clean, parts[(f + 1) % 3], book)
        books.append(book)
        cuts.append({k: threshold(q) for k, q in values.items()})

    def test(d, ff):
        values = {k: np.empty(len(ff)) for k in KEYS}
        loc = {k: np.empty(len(ff), int) for k in KEYS}
        alerts = {k: np.zeros(len(ff), bool) for k in KEYS}
        for f in range(3):
            j = np.flatnonzero(ff == f)
            v, t = scoring(d, j, books[f])
            for k in KEYS:
                values[k][j] = v[k]
                loc[k][j] = t[k]
                alerts[k][j] = v[k] > cuts[f][k]
        return values, alerts, loc

    neg, fp, where = test(clean, fold)
    records = []
    paired = []
    unshifted = {}
    offset = load(name, "shift1")
    offset_ok = offset["original"] == ev["label"]
    offset_score, offset_fp, offset_loc = test(offset, fold)
    ext = read_json(OUT / "unseen_serials.json")
    for tag in (
        [t for t in roles if t != "normal"]
        + ["external", "shift1", "gaussian4", "halfpixel"]
        + ["reflect_shift_" + r for r in OPTIONS["shift_archive"]]
    ):
        data = load(name, tag)
        raw = tag.removeprefix("reflect_shift_")
        attack = raw in roles
        shift = tag != raw
        if tag == "external":
            idx = None
            y = np.array([r["idx"] for r in ext])
            ff = np.array([r["fold"] for r in ext])
        else:
            idx = ids[roles[raw]] if attack else np.arange(len(ok))
            ff = fold[idx]
            y = ev["label"][idx]
        wrong = data["original"] != y
        mask = ok[idx] & wrong if attack else np.ones(len(y), bool)
        z, alarm, loc = test(data, ff)
        if attack and not shift:
            require(np.array_equal(mask, success[roles[raw]]), "same predictions")
            unshifted[raw] = (z, alarm, loc)
        if shift:
            # Hold both clean classifications correct and both cached outputs wrong.
            # Keep the original thresholds. Re-sweeping the shifted negatives is diagnostic only.
            shared = mask & success[roles[raw]] & offset_ok[idx]
            require(shared.any(), "no shared cases")
            original_z, original_flag, original_loc = unshifted[raw]
            for k in KEYS:
                pre, post = original_flag[k][shared], alarm[k][shared]
                a, b = original_z[k][shared], z[k][shared]
                normal, moved = neg[k][idx], offset_score[k][idx]
                paired.append(
                    dict(
                        model=name,
                        attack=raw,
                        group=family(raw),
                        method=k,
                        all_shared=(mask & success[roles[raw]]).sum(),
                        shared=shared.sum(),
                        fp_before=pct(fp[k][idx]),
                        fp_after=pct(offset_fp[k][idx]),
                        before=pct(pre),
                        after=pct(post),
                        gained=(post & ~pre).sum(),
                        lost=(pre & ~post).sum(),
                        auc_before=auc(normal, a),
                        auc_after=auc(moved, b),
                        tpr5_before=pct(a > cut_for_roc(normal)),
                        tpr5_after=pct(b > cut_for_roc(moved)),
                        peak_before=pct(original_loc[k][shared] == 0) if k != "plain" else np.nan,
                        peak_after=pct(loc[k][shared] == 1) if k != "plain" else np.nan,
                        clean_peak_before=(
                            pct(where[k][idx[shared]] == 0) if k != "plain" else np.nan
                        ),
                        clean_peak_after=(
                            pct(offset_loc[k][idx[shared]] == 1) if k != "plain" else np.nan
                        ),
                        peak_pair=(
                            pct((original_loc[k][shared] == 0) & (loc[k][shared] == 1))
                            if k != "plain"
                            else np.nan
                        ),
                        clean_peak_pair=(
                            pct((where[k][idx[shared]] == 0) & (offset_loc[k][idx[shared]] == 1))
                            if k != "plain"
                            else np.nan
                        ),
                    )
                )
        for k, q in z.items():
            row = dict(
                model=name,
                condition=tag,
                method=k,
                group=("shifted_" + family(raw) if shift else family(raw)) if attack else tag,
                n=len(mask),
                flag=pct(alarm[k][mask]),
                wrong=wrong.sum(),
                alerts=alarm[k][mask].sum(),
                peak_center=pct(loc[k][mask] == 0),
                peak_shift=pct(loc[k][mask] == 1),
                fpr=pct(fp[k][idx] if attack else fp[k]),
                fpr_wrong=pct(fp[k][idx][~ok[idx]] if attack else fp[k][~ok]),
            )
            if attack:
                pos = q[mask]
                row.update(
                    pos=mask.sum(),
                    tpr=pct(alarm[k][mask]),
                    auc=auc(neg[k][idx], pos),
                    tpr5=pct(pos > cut_for_roc(neg[k][idx])),
                    gained=(alarm[k] & ~alarm["plain"] & mask).sum(),
                    lost=(~alarm[k] & alarm["plain"] & mask).sum(),
                    shared=(mask & success[roles[raw]]).sum(),
                    tpr_shared=pct(alarm[k][mask & success[roles[raw]]]),
                )
            records.append(row)
    q = pd.DataFrame(records)
    prior = pd.read_csv(OUT / f"{name}_orbit.csv")
    for k, spec in [("plain", "standard"), ("scan", "maximum")]:
        a = q[(q.method == k) & q.condition.isin(roles)].set_index("condition")
        b = prior[prior.method == spec].set_index("condition").loc[a.index]
        for c in ("tpr", "fpr", "auc"):
            require(np.allclose(a[c], b[c]), "scan reference")
    q.to_csv(OUT / f"{name}_location.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / f"{name}_location_pairs.csv", index=False)
    print(name, q.groupby(["method", "group"]).flag.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in sys.argv[1:] or MODELS:
            run(name)
    files = [OUT / f"{name}_location.csv" for name in MODELS]
    if all(p.exists() for p in files):
        q = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        q.to_csv(OUT / "location.csv", index=False)
        q.groupby(["group", "method"]).mean(numeric_only=True).to_csv(OUT / "location_summary.csv")
    files = [OUT / f"{name}_location_pairs.csv" for name in MODELS]
    if all(p.exists() for p in files):
        q = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        q.to_csv(OUT / "location_pairs.csv", index=False)
        summary = q.groupby(["group", "method"])
        counts = ["all_shared", "shared", "gained", "lost"]
        means = [k for k in q.select_dtypes(include=np.number) if k not in counts]
        summary[counts].sum().join(summary[means].mean()).to_csv(OUT / "location_pairs_summary.csv")
