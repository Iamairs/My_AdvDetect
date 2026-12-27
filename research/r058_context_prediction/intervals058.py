"""Resample calibration and test scenes independently, keeping all paired methods together."""
import numpy as np
import pandas as pd

from data058 import P, TAGS, check, digest, write
from metrics058 import table
from report058 import NAME, REPORT, EVAL, all_results
from intervals056 import expand, quantile, rates

PLAN = EVAL["intervals"]
METHODS = list(dict.fromkeys([NAME,*EVAL["pairings"],"direct_relative_same","resnet_ridge","spatial","dss"]))


def draw(scene, rng):
    labels = np.unique(scene)
    n = len(labels)
    w = rng.multinomial(n, np.full(n,1/n), size=PLAN["repeats"])
    return labels, np.row_stack([np.ones(n), w]).astype(np.int32)


def plan(data):
    rng = np.random.default_rng(PLAN["seed"])
    a, b = [draw(data[t]["scene"], rng) for t in ["cal", "normal"]]
    weights = {t:expand(a if t=="cal" else b, data[t]["scene"])
               for t in ["cal","normal","external",*TAGS]}
    return {k: v[:,data[k]["success"]] if k in TAGS else v for k, v in weights.items()}


def series(key, data, scores, weights):
    estimates = {}
    for alpha in (P["alpha"], P["tight"]):
        estimates[alpha,"calibrated"] = quantile(scores["cal"][key], weights["cal"], alpha, True)
        estimates[alpha,"matched"] = quantile(scores["normal"][key], weights["normal"], alpha, False)
    result = {k:{} for k in estimates}
    for tag in ["normal","external",*TAGS]:
        v = scores[tag][key]
        if tag in TAGS:
            v = v[data[tag]["success"]]
        stats = rates(v, weights[tag], *estimates.values())
        for rule, values in zip(estimates, stats, strict=True):
            result[rule][tag] = values
    for obj in result.values():
        for name, keys in [("tpr", TAGS), ("six", TAGS[:6]), ("pair", TAGS[-2:])]:
            obj[name] = np.mean([obj[k] for k in keys], axis=0)
    return result


def summarize(values, point, reference=None):
    rows = []
    for (alpha, rule), result in values.items():
        for name, v in result.items():
            x = v if reference is None else reference[alpha,rule][name]-v
            low, high = np.quantile(x[1:], PLAN["limits"])
            rows.append(dict(method=point if reference is None else NAME,
                             against="level" if reference is None else point, alpha=alpha, rule=rule,
                             metric=name, value=x[0], low=low, high=high))
    return rows


def main():
    data, scores, _ = all_results()
    weights = plan(data)
    stats = {key: series(key, data, scores, weights) for key in METHODS}
    summary = pd.read_csv(REPORT/"summary.csv", encoding="utf-8")
    rows = []
    for k, v in stats.items():
        for (alpha, rule), part in v.items():
            ref = summary[(summary.alpha==alpha)&(summary.rule==rule)&(summary.method==k)].iloc[0]
            np.testing.assert_allclose([part[t][0] for t in ["tpr","normal","external","six","cw","deepfool"]],
                                       [ref.tpr, ref.fpr, ref.external_fpr, ref.six, ref.cw, ref.df])
        rows.extend(summarize(v,k))
        if k!=NAME:
            rows.extend(summarize(v,k,stats[NAME]))
    out = pd.DataFrame(rows)
    table(out, "intervals")
    print(out[(out.method==NAME)&(out.against.isin(["level","direct"]))&
              (out.metric.isin(["tpr","normal","external","six","pair"]))&
              (out.alpha==P["alpha"])].round(5).to_string(index=False))
    write(REPORT/"intervals.json", dict(script=digest(__file__), settings=PLAN, rows=len(out),
                                        data=digest(REPORT/"summary.csv"), result=digest(REPORT/"intervals.csv")))


if __name__ == "__main__":
    main()
