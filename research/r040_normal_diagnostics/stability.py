"""Paired repeats of target recalibration and robust location/scale controls."""

import numpy as np
import pandas as pd
from assets import CFG, OUT, AUDIT, PLAN, load, require
from score import threshold


def repeats(name):
    src, _, ev = load(name)
    m = len(src["cal_angle"])
    r = np.load(OUT / f"{name}_details.npz")["layers"]
    source = r[:m]
    base = ev["layer_soft"]
    target = r[m:].reshape(*base.shape, 2, 3)
    normal = source.mean(2).min(1)
    t = threshold(normal)
    sc = ev["scene"]
    y = ev["label"]
    p = ev["predictions"]
    hit = (p[0] == y) & (p != y)
    # Use the same top-1 candidate in both domains when estimating a layer scale.
    # At evaluation, aggregate reweighted scores and minimize over BOTH candidates.
    med = np.median(source[:, 0, :], axis=0)
    for trial in range(CFG["calibration_trials"]):
        rng = np.random.default_rng(CFG["calibration_seed"] + trial)
        pool = rng.permutation(np.unique(sc))[: CFG["calibration_scenes"]]
        ca = rng.permutation(np.flatnonzero(np.isin(sc, pool)))
        te = np.flatnonzero(~np.isin(sc, pool))
        require(len(ca) >= max(CFG["budgets"]), "size")
        for k in CFG["budgets"]:
            ids = ca[:k]
            ratio = med / np.median(target[0, ids, 0, :], axis=0)
            q = (target[:, te] * ratio).mean(3).min(2)
            for method, z, cut in [
                ("direct", base[:, te], threshold(base[0, ids])),
                ("median", base[:, te], t * np.median(base[0, ids]) / np.median(normal)),
                ("by_layer", q, t),
            ]:
                flags = z > cut
                tprs = [100 * flags[j, hit[j, te]].mean() for j in range(1, len(z))]
                yield dict(
                    model=name,
                    trial=trial,
                    method=method,
                    n_cal=k,
                    n_test=len(te),
                    fpr=100 * flags[0].mean(),
                    tpr=np.mean(tprs),
                    threshold=cut,
                )


if __name__ == "__main__":
    q = pd.DataFrame(row for name in PLAN["models"] for row in repeats(name))
    old = pd.read_csv(AUDIT / "budget.csv").query("cal_source=='15deg'")
    keys = ["model", "n_cal", "trial"]
    cols = ["n_test", "threshold", "tpr", "fpr"]
    require(
        np.allclose(
            q.query("method=='direct'").sort_values(keys)[cols], old.sort_values(keys)[cols]
        ),
        "previous sensitivity results",
    )
    q.to_csv(OUT / "stability.csv", index=False)
    q["deviation"] = (q.fpr - 100 * CFG["alpha"]).abs()
    tab = q.groupby(["n_cal", "method"]).agg(
        fpr=("fpr", "mean"),
        tpr=("tpr", "mean"),
        mae=("deviation", "mean"),
        p10=("fpr", lambda x: x.quantile(0.1)),
        p90=("fpr", lambda x: x.quantile(0.9)),
    )
    print(tab.round(3))
    tab.to_csv(OUT / "stability_summary.csv")
