"""Are the strongest signed preferences repeated in a disjoint set of positions?"""
import argparse
import numpy as np
from scipy.special import expit

from common051 import Q, OUT, TAGS, data, require, save_table, select_images, setup
from scores051 import read_scores
from capture051 import load
from order051 import trained, predict
from diagnose051 import auc

K = max(Q["counts"])


def evidence(delta, weights, positions):
    d = delta[:, positions]
    n, k, classes = d.shape
    left, right = np.triu_indices(classes, 1)
    out = np.zeros((n, classes, classes))
    margin = d[:, :, left]-d[:, :, right]
    votes = (abs(margin) > Q["min_logit_diff"])*np.sign(margin)
    tally = np.einsum("nkp,nk->np", votes, weights[:, positions], dtype=float)
    out[:, left, right] = tally/np.sqrt(k)
    out[:, right, left] = -tally/np.sqrt(k)
    return out


def strongest(matrix):
    n, c, _ = matrix.shape
    a = matrix.copy()
    a[:, np.arange(c), np.arange(c)] = -np.inf
    u, v = np.divmod(a.reshape(n, -1).argmax(1), c)
    return u, v, matrix[np.arange(n), u, v]


def split_test(delta, weights, a, select):
    n, k, _ = delta.shape
    i = np.arange(n)
    first = evidence(delta, weights, slice(0, k//2))
    second = evidence(delta, weights, slice(k//2, k))
    u, v, val = strongest(first)
    r, s, _ = strongest(second)
    f, g, maxv = strongest((first+second)/np.sqrt(2))
    readout = second[i, u, v]
    pred, y = a["pred"], a["label"]
    runner = a["runner"]
    def freq(z):
        return z[select].mean()
    stats = dict(n=int(select.sum()), first_median=np.median(val[select]),
                 second_median=np.median(readout[select]), positive=freq(readout > 0),
                 repeat_both=freq((u == r) & (v == s)), repeat_opposed=freq(v == s),
                 repeat_favored=freq(u == r), full_from_pred=freq(f == pred),
                 full_to_label=freq(g == y), full_both=freq((f == pred) & (g == y)),
                 original_second=freq(runner == y))
    return readout, maxv, stats


def process(tag, x, model):
    a = read_scores(tag, K)
    rec = load(tag, K)
    inputs, idx = select_images(tag, x)
    require(np.array_equal(rec["index"], idx), tag)
    logits, diff = predict(model, inputs, rec["coords"])
    good = diff != 0
    weights = good * expit(-np.sign(diff)*logits.astype(float))
    sel = a["success"] if tag in TAGS else np.ones(len(idx), dtype=bool)
    result, saved = [], {}
    for name, w in (("corrected", weights), ("raw", good*.5)):
        val, full, row = split_test(rec["delta"], w, a, sel)
        np.testing.assert_allclose(full, a[name+"_max"], rtol=1e-6, atol=1e-6)
        saved[name] = val
        result.append(dict(tag=tag, kind=name, **row))
    data.store_pack(OUT/"disjoint"/(tag+".npz"), saved, dict(tag=tag))
    save_table("disjoint/"+tag, result)
    print(tag, "median on second half", round(result[0]["second_median"], 3),
          "same direction", round(result[0]["repeat_both"], 4), flush=True)


def report():
    import pandas as pd
    from evaluate051 import thresholds
    rows = []
    for tag in Q["priority"]:
        a = read_scores(tag, K)
        part = pd.read_csv(OUT/"disjoint"/(tag+".csv"), encoding="utf-8")
        for _, r in part.iterrows():
            kind = r["kind"]
            cutoff = thresholds(data.read_pack(OUT/"disjoint/calibration.npz"), kind)[0]
            neg = data.read_pack(OUT/"disjoint/normal.npz")[kind]
            vals = data.read_pack(OUT/"disjoint"/(tag+".npz"))[kind]
            if tag in TAGS:
                vals = vals[a["success"]]
            rows.append(dict(r.to_dict(), auc_against_normal=auc(vals, neg), threshold=cutoff,
                             alarms=int((vals > cutoff).sum()), alarm_rate=float((vals > cutoff).mean())))
    s = save_table("disjoint_summary", rows)
    print(s[s.kind=="corrected"].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    setup()
    if args.report:
        report()
    else:
        model, x = trained(), data.clean("normal")
        for t in args.tags or Q["priority"]:
            process(t, x, model)
