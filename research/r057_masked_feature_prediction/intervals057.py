"""Resample parent scenes together across methods, inputs, conditions and vehicles."""
import numpy as np
import pandas as pd
from base057 import EVAL, S, TAGS, P, OUT, check, digest, write
from report057 import FAMILIES, read_groups, selected, save, REPORT
from intervals056 import expand, quantile, rates

ALPHA = EVAL["alpha"]


def draw(groups, rng):
    keys = np.unique(groups)
    n = len(keys)
    extra = rng.multinomial(n, np.full(n, 1/n), size=EVAL["repeats"])
    return keys, np.vstack([np.ones(n, dtype=np.int32), extra]).astype(np.int32)


def weight_plan(data):
    n = data["normal"]
    c = n["fold"] == S["calibration"]
    t = n["fold"] == S["test"]
    rng = np.random.default_rng(EVAL["seed"])
    cal = draw(n["scene"][c], rng)
    test = draw(n["scene"][t], rng)
    parts = {k: selected(d, k) for k,d in data.items()}
    w = {k: expand(test, d["scene"][parts[k]]) for k,d in data.items()}
    return c, expand(cal, n["scene"][c]), parts, w


def method_series(data, key, plan):
    c, wc, parts, w = plan
    z = data["normal"][key]
    p = quantile(z[c], wc, ALPHA, True)
    q = quantile(z[parts["normal"]], w["normal"], ALPHA, False)
    out = {}
    for tag, a in data.items():
        r, u = rates(a[key][parts[tag]], w[tag], p, q)
        out[tag] = r
        out["scan_"+tag] = u
    for family, members in FAMILIES.items():
        for pre in ("", "scan_"):
            out[pre+family] = np.mean([out[pre+k] for k in members], 0)
    return out


def describe(key, against, metric, arr):
    lo, hi = np.quantile(arr[1:], EVAL["percentiles"])
    return dict(method=key, reference=against, metric=metric, estimate=arr[0],
                lo=lo, hi=hi, repeats=len(arr)-1)


def main():
    data = read_groups()
    summary = pd.read_csv(REPORT / "summary.csv", encoding="utf-8")
    main_table = summary[(summary.family=="eight") & (summary.alpha==ALPHA)].set_index("method")
    plan = weight_plan(data)
    methods = [*EVAL["interest"], *EVAL["reference"], "dss", "signed_error", "signed_replace"]
    values = {key:method_series(data,key,plan) for key in methods}
    rows = []
    for key, v in values.items():
        rec = main_table.loc[key]
        np.testing.assert_allclose([v[k][0] for k in ["eight","scan_eight","normal","external"]],
                                   [rec.tpr,rec.scan_tpr,rec.fpr,rec.external_fp/S["external"]])
        for metric, a in v.items():
            rows.append(describe(key, "level", metric, a))
            if key in EVAL["interest"]:
                for b in methods:
                    if b!=key:
                        rows.append(describe(key, b, metric, a-values[b][metric]))
    h = save("intervals",rows)
    print(h[(h.method == "replace") & h.reference.isin(["error","ridge","occlude","mean_replace"])
            & h.metric.isin(["eight","scan_eight","scan_external"])].round(4).to_string(index=False))
    write(REPORT / "resample.json",
          dict(script=digest(__file__), identity=digest(REPORT/"audit.json"),
               intervals=digest(REPORT/"intervals.csv"), rows=len(h)))


if __name__ == "__main__":
    main()
