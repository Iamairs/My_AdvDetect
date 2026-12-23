"""Learn the distribution of normal *within-chip* changes in a disjoint fit fold."""

import numpy as np
import pandas as pd
import yaml
from sklearn.covariance import oas
from threadpoolctl import threadpool_limits

from common import OUT, OLD, HERE, MODELS, PLAN, require, split, threshold
from decision import fold_array
from evaluate import inputs, pct, auc, cut_for_roc, family
from response import zero_mean

RULE = yaml.safe_load((HERE / "response_structure.yaml").read_text("utf8"))
EPS = RULE["floors"]


def features(name, info):
    n = PLAN["models"][name]["n_cal"]
    with np.load(OUT / f"{name}_views.npz") as views, np.load(OLD / f"{name}_features.npz") as main:
        h = np.vstack([main["x2"], views["x2"]]).astype(float) - views["mean2"][n:]
        z = info["distribution"].astype(float)
        q = views["views"][n:].astype(float)
    avg = q.mean(1)
    classes = z.argmax(1)
    own = np.arange(len(h)), classes
    other = avg.copy()
    other[own] = -np.inf
    margin = other.max(1) - avg[own]
    lost = (q.argmax(2) != classes[:, None]).all(1) & (avg.argmax(1) != classes)
    d = zero_mean(z - avg)
    return (
        h,
        d,
        dict(
            four_margin=np.min(
                np.where(np.eye(z.shape[1])[classes, None, :] > 0, -np.inf, q).max(2)
                - q[np.arange(len(q)), :, classes],
                1,
            ),
            neighbor_gap=margin,
            voter=lost,
            center_margin=-np.diff(np.sort(z)[:, -2:], axis=1)[:, 0],
            signed_curvature=d[own],
        ),
    )


def covariance_energy(x, fit):
    require(RULE["covariance"] == "oas", "covariance rule")
    mu = x[fit].mean(0)
    q = x - mu
    cov, shrink = oas(q[fit], assume_centered=True)
    diag = (q * q / np.maximum(np.diag(cov), EPS)).sum(1)
    v = np.linalg.inv(cov + np.eye(cov.shape[0]) * EPS)
    full = np.einsum("ij,ij->i", q @ v, q)
    return diag, full, shrink


def per_fold(h, d, aux, fit):
    scaled = lambda x: x / max(np.quantile(x[fit], RULE["quantile"]), EPS)
    raw = scaled(np.mean(h * h, 1))
    output = scaled(np.sum(d * d, 1))
    diag, full, a = covariance_energy(h, fit)
    _, logit, b = covariance_energy(d, fit)
    join = np.column_stack(
        [x / max(np.linalg.norm(x[fit]) / np.sqrt(len(fit)), EPS) for x in (h, d)]
    )
    _, both, c = covariance_energy(join, fit)
    conflict = aux["voter"]

    def priority(x):
        return x / (1 + x) + conflict

    early = np.maximum(scaled(full), output)
    values = dict(
        standard=priority(np.maximum(raw, output)),
        curvature_covariance=priority(early),
        curvature_no_vote=early,
        curvature_diag=priority(np.maximum(scaled(diag), output)),
        curvature_only=scaled(full),
        curvature_joint=priority(scaled(both)),
        logits_covariance=priority(np.maximum(raw, scaled(logit))),
        **{k: v.astype(float) for k, v in aux.items()},
    )
    require(set(values) == set(RULE["controls"]), "method roster")
    return values, dict(
        shrink_h=a, shrink_z=b, shrink_both=c, unit_h=np.quantile(full[fit], RULE["quantile"])
    )


def inspect(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    h, d, aux = features(name, info)
    require(np.allclose((h * h).mean(1), s["view_late"], rtol=1e-4, atol=1e-7), "h")
    require(np.allclose((d * d).sum(1), s["centered"], rtol=1e-6, atol=1e-7), "z")
    parts = split(ev["scene"])
    fold = fold_array(len(ok), parts)[ids]
    negs = {k: np.empty(len(ids)) for k in RULE["controls"]}
    alarms = {k: np.zeros(len(ids), bool) for k in negs}
    params = []
    for f in range(3):
        fit = parts[(f + 2) % 3]
        ca = parts[(f + 1) % 3]
        vals, book = per_fold(h, d, aux, fit)
        test = fold == f
        for k, q in vals.items():
            cut = threshold(q[ca])
            book["cut_" + k] = cut
            negs[k][test] = q[test]
            alarms[k][test] = q[test] > cut
        params.append(dict(model=name, fold=f, **book))
    with np.load(OUT / f"{name}_self.npz") as old:
        require(np.array_equal(alarms["standard"], old["self_consensus_flag"]), "baseline replay")
        require(
            np.allclose(negs["standard"], old["self_consensus"], rtol=1e-5, atol=1e-6),
            "score replay",
        )
    records = []
    for tag, j in roles.items():
        if tag == "normal":
            continue
        i = ids[j]
        yes = success[j]
        for k, v in negs.items():
            neg = v[i]
            pos = v[j][yes]
            fp = alarms[k][i]
            tp = alarms[k][j][yes]
            before = alarms["standard"][j][yes]
            cut = cut_for_roc(neg)
            records.append(
                dict(
                    model=name,
                    group=family(tag),
                    condition=tag,
                    method=k,
                    n=len(i),
                    pos=len(pos),
                    fpr=pct(fp),
                    fpr_wrong=pct(fp[~ok[i]]),
                    tpr=pct(tp),
                    tpr5=pct(pos > cut),
                    fpr5=pct(neg > cut),
                    auc=auc(neg, pos),
                    auc_wrong=auc(neg[~ok[i]], pos),
                    gained=(~before & tp).sum(),
                    lost=(before & ~tp).sum(),
                )
            )
    return records, params


if __name__ == "__main__":
    with threadpool_limits(1):
        reports = [inspect(m) for m in MODELS]
    q = pd.DataFrame([r for rows, _ in reports for r in rows])
    q.to_csv(OUT / "response_structure.csv", index=False)
    pd.DataFrame([r for _, rows in reports for r in rows]).to_csv(
        OUT / "response_fits.csv", index=False
    )
    g = q.groupby(["group", "method"])[
        ["auc", "tpr", "tpr5", "fpr", "fpr_wrong", "auc_wrong"]
    ].mean()
    g.to_csv(OUT / "response_structure_summary.csv")
    print(g.tpr.unstack(0).join(g.loc["primary"][["auc", "fpr", "fpr_wrong"]]).round(3).to_string())
