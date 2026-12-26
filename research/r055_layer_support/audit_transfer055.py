"""Keep both classifiers, the clean scale, and all thresholds unchanged when inputs transfer."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from source055 import TAGS, require
from screen055 import metrics, threshold
from report055 import KEY, load_validation, measure, readouts, align, save
from transfer055 import T, M, B, pair


def location(x):
    z = x.astype(float)
    order = np.sort(z, axis=1)
    return dict(
        two_sided_gap=order[:, -1] - order[:, -2],
        two_sided_norm=z.std(1),
        two_sided_log_odds=order[:, -1] - logsumexp(order[:, :-1], axis=1),
    )


def simple(data):
    typical = {k: np.median(v) for k, v in location(data["fit"][M]).items()}
    require(set(typical) == set(T["simple_controls"]), "single-model controls")
    scores = {
        t: {k: abs(v - typical[k]) for k, v in location(a[M]).items()} for t, a in data.items()
    }
    df, s = metrics(scores, data)
    save("single", df)
    save("single_summary", s.reset_index())
    print((s[["tpr", "six", "cw", "deepfool", "normal", "external"]] * 100).round(2).to_string())


def run():
    data = load_validation(M)
    n = data["normal"]
    scores, ratio = measure(data, M, B)
    q = {k: threshold(scores["cal"][k]) for k in T["methods"]}
    rows = []
    for source in [M, *T["sources"]]:
        for t in ["normal", "external", *TAGS] if source == M else TAGS:
            a = data[t] if source == M else pair(source, t)
            x, u = a[M].astype(float), a[B].astype(float)
            pred = x.argmax(1)
            same = pred == u.argmax(1)
            high = (
                same
                & (softmax(x, axis=1).max(1) > T["high_probability"])
                & (softmax(u, axis=1).max(1) > T["high_probability"])
            )
            if t in TAGS:
                j = align(n, a)
                ok = n["pred"][j] == a["label"]
                changed = ok & (pred != a["label"])
                valid = a["success"] & changed
                if source == M:
                    require(np.array_equal(valid, a["success"]), "baseline success")
            else:
                ok = changed = valid = np.ones(len(x), bool)
            raw = readouts(x, u, ratio)
            for method, cut in q.items():
                alarm = raw[method] > cut
                rows.append(
                    dict(
                        source=source,
                        tag=t,
                        method=method,
                        cut=cut,
                        total=len(x),
                        source_success=a["success"].sum(),
                        eligible=(a["success"] & ok).sum(),
                        all_flips=changed.sum(),
                        all_detected=(changed & alarm).sum(),
                        n=valid.sum(),
                        tp=(alarm & valid).sum(),
                        tpr=alarm[valid].mean() if valid.any() else np.nan,
                        same=(same & valid).sum(),
                        same_tp=(same & valid & alarm).sum(),
                        high=(high & valid).sum(),
                        high_tp=(high & valid & alarm).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    save("transfer", df)
    for source in [M, *T["sources"]]:
        v = df[(df.method == KEY) & (df.source == source) & df.tag.isin(TAGS)]
        print(source, v[["n", "tp", "same", "same_tp", "high", "high_tp"]].sum().to_dict())
        print((100 * v.tpr).round(2).tolist())
    simple(data)


if __name__ == "__main__":
    run()
