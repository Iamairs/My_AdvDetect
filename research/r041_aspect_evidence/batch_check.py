"""Near ties in old supplementary outputs can change the denominator across GPU batch sizes."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import P, OUT, MODELS, CFG, SUP, require, read_json, sha, threshold, split
from evaluate import inputs, pct
from signals import inputs as load_signals
from evidence import Library
from response import zero_mean
from decision import fold_array, apply, fit_scales


def run(name):
    ev, scores, info, ids, roles, ok, success = inputs(name)
    _, bank, _, _, m, _, _, _, _, view = load_signals(name)
    path = OUT / f"{name}_legacy.npz"
    require(sha(path) == read_json(path.with_suffix(".json"))["sha256"], name)
    b = dict(np.load(path))
    start = roles[P["supplementary"][0]].start
    z = b["logits"]
    p = z.argmax(1)
    h = [b[f"x{i}"] for i in range(3)]
    order = np.argsort(-z, kind="stable", axis=1)
    table = Library(bank, view["ref"])
    coarse = table.score(h, order[:, :2], ev["az"][ids[start:]])["original"].min(1)
    # Freeze the four translated controls at the same batch size for both tests.
    # Only the unshifted output changes, isolating the prediction/denominator effect.
    avg = zero_mean(view["views"][m + start :].astype(float)).mean(1)
    raw = ((zero_mean(z) - avg) ** 2).sum(1)
    late = ((h[-1] - view["mean2"][m + start :]) ** 2).mean(1)
    b32 = dict(original=coarse, centered=raw, view_late=late)
    methods = ["original", "centered", "view_late", "union"]
    parts = split(ev["scene"])
    f = fold_array(len(ok), parts)[ids]
    scales, cuts = fit_scales(scores, parts, methods)
    _, fl = apply(scores, methods, f, scales, cuts)
    _, fl32 = apply(b32, methods, f[start:], scales, cuts)
    rows = []
    for role in P["supplementary"]:
        a = roles[role]
        j = slice(a.start - start, a.stop - start)
        base = np.load(SUP.parent / name / f"{role}_scores.npz")
        require(np.array_equal(p[j], base["predictions"]), "old predictions")
        old = ok[ids[a]] & (p[j] != ev["label"][ids[a]])
        curr = success[a]
        both = old & curr
        changed = info["order"][a, 0] != p[j]
        margin = np.diff(np.sort(info["distribution"][a], axis=1)[:, -2:], axis=1).ravel()
        for k in methods:
            rows.append(
                dict(
                    model=name,
                    attack=role,
                    method=k,
                    n=len(old),
                    changed=changed.sum(),
                    pos16=curr.sum(),
                    pos32=old.sum(),
                    common=both.sum(),
                    max_gap=margin[changed].max() if changed.any() else 0.0,
                    tpr16=pct(fl[k][a][curr]),
                    tpr32=pct(fl32[k][j][old]),
                    tpr_common16=pct(fl[k][a][both]),
                    tpr_common32=pct(fl32[k][j][both]),
                )
            )
    return rows


if __name__ == "__main__":
    with threadpool_limits(1):
        q = pd.DataFrame(row for name in MODELS for row in run(name))
    q.to_csv(OUT / "batch_audit.csv", index=False)
    print(q[q.method == "centered"].round(4).to_string(index=False))
    print(q.groupby("method")[["tpr16", "tpr32", "tpr_common16", "tpr_common32"]].mean().round(3))
