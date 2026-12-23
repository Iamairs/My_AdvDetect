"""Exploratory relative-angle geometry and joint-score controls, with a held-out threshold."""

import sys
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from common import HERE, OUT, MODELS, require, sha, read_json, verified, split, threshold
from decision import fold_array
from evaluate import inputs, pct, family, cut_for_roc, auc
from signals import inputs as feature_pack
from geometry import locals_for_grid, local

RULE = yaml.safe_load((HERE / "angular_contrast.yaml").read_text("utf8"))
EPS = RULE["floor"]


def contrast(arr):
    # Distances are per prediction candidate. Subtract/divide before choosing one candidate.
    current = arr[0]
    other = np.mean(arr[1:], axis=0)
    axis = np.minimum(arr[0], arr[2])
    across = (arr[1] + arr[3]) * 0.5
    return dict(
        original=current.min(1),
        far=other.min(1),
        advantage=(current - other).min(1),
        ratio=(current / np.maximum(other, EPS)).min(1),
        axis_ratio=(axis / np.maximum(across, EPS)).min(1),
    )


def geometry(name, ev, s, info, ids, ext):
    src, bank, _, keep, _ = verified(name)
    table, _ = locals_for_grid(bank, src["train_scene"][keep])
    _, _, _, _, m, x, _, order, az, _ = feature_pack(name)
    file = OUT / f"{name}_external_features.npz"
    require(sha(file) == read_json(file.with_suffix(".json"))["sha256"], file)
    raw = dict(np.load(file))
    extra = read_json(OUT / "unseen_serials.json")
    q = [np.vstack([a[m:], raw[f"x{j}"]]) for j, a in enumerate(x)]
    labels = np.vstack([order[m:, :2], np.argsort(-raw["logits"], axis=1, kind="stable")[:, :2]])

    def calc(theta):
        d = [
            local(table, q, labels, theta + offset)["layers"].mean(2) for offset in RULE["cardinal"]
        ]
        return contrast(d)

    measures = calc(np.r_[ev["az"][ids], [r["az"] for r in extra]])
    est = calc(np.r_[info["mode"], ext["mode"]])
    measures.update(
        estimated=est["original"], est_ratio=est["ratio"], est_advantage=est["advantage"]
    )
    require(set(measures) == set(RULE["measurements"]), "angular controls")
    for k in RULE["replay"]:
        require(np.allclose(measures[k], np.r_[s[k], ext[k]], atol=1e-5), k)
    return measures


def combine(bank, e, d, conflict, fit):
    normalize = lambda x: x / max(np.quantile(x[fit], RULE["quantile"]), EPS)

    def surprise(x):
        ref = np.sort(x[fit])
        return -np.log((1 + len(ref) - np.searchsorted(ref, x, side="left")) / (1 + len(ref)))

    a = normalize(bank)
    b = np.maximum(normalize(e), normalize(d))
    c = surprise(bank) + surprise(b)

    def vote(v):
        return v / (1 + v) + conflict

    result = dict(
        vote=vote(b),
        maximum=vote(np.maximum(a, b)),
        minimum=vote(np.minimum(a, b)),
        product=vote(a * b),
        average=vote((a + b) / 2),
        fisher=vote(c),
        fisher_no_vote=c,
        fisher_no_bank=vote(surprise(b)),
        product_no_vote=a * b,
    )
    require(set(result) == set(RULE["combinations"]), "combination controls")
    return result


def run(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    p = OUT / "controls" / name / "external.npz"
    require(sha(p) == read_json(p.with_suffix(".json"))["sha256"], p)
    ext = dict(np.load(p))
    measures = geometry(name, ev, s, info, ids, ext)
    parts = split(ev["scene"])
    meta = read_json(OUT / "unseen_serials.json")
    fold = np.r_[fold_array(len(ok), parts)[ids], [r["fold"] for r in meta]]
    ext_ix = np.arange(len(ids), len(fold))
    ext_ok = ext["pred"] == np.array([r["idx"] for r in meta])

    def cat(k):
        return np.r_[s[k], ext[k]]

    late = cat("view_late")
    output = cat("centered")
    conflict = (cat("overlap") > 0) & (cat("flip") == 1)
    values = {}
    alarms = {}
    for f in range(3):
        fit = parts[(f + 2) % 3]
        cal = parts[(f + 1) % 3]
        test = fold == f
        scores = {**measures}
        for k in RULE["banks"]:
            q = combine(measures[k], late, output, conflict, fit)
            scores.update(
                {
                    k + "_" + key: a
                    for key, a in q.items()
                    if k == "original" or key not in ("vote", "fisher_no_bank")
                }
            )
        for k, z in scores.items():
            if f == 0:
                values[k] = np.empty(len(fold))
                alarms[k] = np.empty(len(fold), bool)
            t = threshold(z[cal])
            values[k][test] = z[test]
            alarms[k][test] = z[test] > t
    with np.load(OUT / f"{name}_self.npz") as a:
        for k, old in [
            ("original", "original"),
            ("original_vote", "self_consensus"),
            ("original_maximum", "self_plus_bank"),
        ]:
            require(
                np.array_equal(alarms[k][: len(ids)], a[old + "_flag"]), "unchanged control " + k
            )
    rows = []
    for role, j in roles.items():
        if role == "normal":
            continue
        i = ids[j]
        hit = success[j]
        for key, z in values.items():
            alert = alarms[key]
            t = cut_for_roc(z[i])
            a = alert[i]
            b = alert[j][hit]
            old = alarms["original_vote"][j][hit]
            rows.append(
                dict(
                    model=name,
                    condition=role,
                    group=family(role),
                    method=key,
                    pos=hit.sum(),
                    auc=auc(z[i], z[j][hit]),
                    fpr=pct(a),
                    fpr_wrong=pct(a[~ok[i]]),
                    tp=b.sum(),
                    tpr=pct(b),
                    tpr5=pct(z[j][hit] > t),
                    fpr5=pct(z[i] > t),
                    external=pct(alert[ext_ix]),
                    external_right=pct(alert[ext_ix][ext_ok]),
                    external_wrong=pct(alert[ext_ix][~ext_ok]),
                    gained=(b & ~old).sum(),
                    lost=(old & ~b).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / f"{name}_angular_contrast.csv", index=False)
    np.savez(OUT / f"{name}_angular_distances.npz", **measures)
    print(name, "replay ok", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in sys.argv[1:] or MODELS:
            run(name)
    paths = [OUT / f"{name}_angular_contrast.csv" for name in MODELS]
    if all(f.exists() for f in paths):
        q = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        q.to_csv(OUT / "angular_contrast.csv", index=False)
        s = q.groupby(["group", "method"]).mean(numeric_only=True)
        s.to_csv(OUT / "angular_contrast_summary.csv")
        print(
            s.tpr.unstack(0)
            .join(s.loc["primary"][["fpr", "fpr_wrong", "external"]])
            .round(3)
            .to_string()
        )
