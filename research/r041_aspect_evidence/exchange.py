"""Same five model evaluations, different measurements of disagreement."""

import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax
from common import HERE, OUT, MODELS, PLAN, require, split, threshold, EPS
from response import zero_mean
from evaluate import inputs, pct, auc, cut_for_roc, family
from decision import fold_array

RULE = yaml.safe_load((HERE / "exchange.yaml").read_text("utf8"))


def energy(v):
    return (v * v).sum(-1)


def measure(z, v, deep, spread):
    z = z.astype(float)
    v = v.astype(float)
    prob = softmax(z, axis=1)
    probv = softmax(v, axis=2)
    diff = np.abs(prob[:, None] - probv).sum(2)
    a, b = zero_mean(z), zero_mean(v)
    delta = energy(a[:, None] - b)
    centered = energy(a - b.mean(1))
    within = energy(b - b.mean(1, keepdims=True)).mean(1)
    require(
        np.allclose(centered + within, delta.mean(1), rtol=1e-10, atol=1e-12), "variance identity"
    )
    labels = v.argmax(2) != z.argmax(1)[:, None]
    unanimous = labels.all(1) & (v.mean(1).argmax(1) != z.argmax(1))
    one = energy(b[:, 0] - b[:, 1]) / 4
    two = energy(b[:, 2] - b[:, 3]) / 4
    channel = dict(
        change_count=labels.sum(1),
        all_flip=unanimous.astype(float),
        probability_max=diff.max(1),
        probability_avg=diff.mean(1),
        probability_after=np.abs(prob - probv.mean(1)).sum(1),
        logit_max=delta.max(1),
        logit_avg=delta.mean(1),
        logit_one=delta[:, 0],
        logit_horizontal=energy(a - b[:, :2].mean(1)),
        logit_centered=centered,
        logit_raw=energy(z - v.mean(1)),
        logit_first=(one + two) * 0.5,
        logit_spread=within,
        deep_avg=deep + spread,
        deep_spread=spread,
        deep_centered=deep,
    )
    return channel


def fitted(x, fit):
    scaled = lambda k: x[k] / max(np.quantile(x[k][fit], RULE["quantile"]), EPS)
    peak = np.maximum(scaled("deep_centered"), scaled("logit_centered"))
    avg = np.maximum(scaled("deep_avg"), scaled("logit_avg"))
    methods = dict(
        **x, combined_avg=avg, combined=peak, combined_vote=peak / (1 + peak) + x["all_flip"]
    )
    require(set(methods) == set(RULE["metrics"]), "metrics roster")
    return methods


def inspect(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    m = PLAN["models"][name]["n_cal"]
    with np.load(OUT / f"{name}_views.npz") as d:
        x = measure(
            info["distribution"], d["views"][m:], s["view_late"], d["spread"][m:, 2].astype(float)
        )
    require(np.allclose(x["logit_centered"], s["centered"], atol=1e-9), "centered output")
    events = {k: np.empty(len(ids)) for k in RULE["metrics"]}
    alerts = {k: np.empty(len(ids), bool) for k in RULE["metrics"]}
    parts = split(ev["scene"])
    fold = fold_array(len(ok), parts)[ids]
    for f in range(3):
        all_values = fitted(x, parts[(f + 2) % 3])
        ix = fold == f
        for k, v in all_values.items():
            t = threshold(v[parts[(f + 1) % 3]])
            events[k][ix] = v[ix]
            alerts[k][ix] = v[ix] > t
    with np.load(OUT / f"{name}_self.npz") as old:
        for k, t in [("combined", "deep_and_output"), ("combined_vote", "self_consensus")]:
            require(
                np.allclose(events[k], old[t]) and np.array_equal(alerts[k], old[t + "_flag"]), k
            )
    records = []
    breakdown = []
    for role, j in roles.items():
        if role == "normal":
            hit = np.ones(len(ok), bool)
        else:
            hit = success[j]
        for mode in ("deep", "logit"):
            term = x[mode + "_centered"][j][hit]
            within = x[mode + "_spread"][j][hit]
            share = term / np.maximum(term + within, EPS)
            breakdown.append(
                dict(
                    model=name,
                    condition=role,
                    block=mode,
                    n=len(share),
                    group=family(role) if role != "normal" else "normal",
                    med_change=np.median(term),
                    med_spread=np.median(within),
                    med_share=np.median(share),
                    q25=np.quantile(share, 0.25),
                    q75=np.quantile(share, 0.75),
                )
            )
        if role == "normal":
            continue
        i = ids[j]
        for k, z in events.items():
            neg = z[i]
            pos = z[j][hit]
            alpha = cut_for_roc(neg)
            fp = alerts[k][i]
            tp = alerts[k][j][hit]
            records.append(
                dict(
                    model=name,
                    condition=role,
                    group=family(role),
                    method=k,
                    n=len(i),
                    pos=hit.sum(),
                    fp=fp.sum(),
                    fpr=pct(fp),
                    fpr_wrong=pct(fp[~ok[i]]),
                    tp=tp.sum(),
                    tpr=pct(tp),
                    auc=auc(neg, pos),
                    fpr5=pct(neg > alpha),
                    tpr5=pct(pos > alpha),
                    auc_all=auc(neg, z[j]),
                    tpr_all=pct(alerts[k][j]),
                )
            )
    return records, breakdown


if __name__ == "__main__":
    studies = [inspect(m) for m in MODELS]
    for tag, rows in zip(["exchange", "share"], zip(*studies)):
        q = pd.DataFrame([r for g in rows for r in g])
        q.to_csv(OUT / f"{tag}.csv", index=False)
        if tag == "exchange":
            t = q.groupby(["group", "method"])[
                ["tpr", "fpr", "fpr_wrong", "tpr5", "fpr5", "auc", "auc_all", "tpr_all"]
            ].mean()
            t.to_csv(OUT / "exchange_summary.csv")
            print(
                t.tpr.unstack(0)
                .join(t.loc["primary"][["fpr", "fpr_wrong", "tpr5", "auc"]])
                .round(3)
                .to_string()
            )
        else:
            print(q.groupby(["group", "block"]).med_share.mean().unstack().round(3))
