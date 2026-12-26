"""Post-hoc questions. Do we need the auxiliary network, and what do the other classes add?"""

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.covariance import LedoitWolf

from source055 import TAGS, require
from screen055 import metrics, threshold
from path055 import center, segment, scale_on_normal, Q
from report055 import KEY, V, ORD, load_validation, save


def split_energy(delta, y):
    """Orthogonal components of a centered difference: winner vs rest, and within rest."""
    k = delta.shape[1]
    top = delta[np.arange(len(y)), y] ** 2 / (k - 1)
    rest = (delta**2).mean(1) - top
    return top, np.maximum(0, rest)


def diagnose_pair(data, main, aux):
    fit = data["fit"]
    ratio = scale_on_normal(fit[main], fit[aux])
    a, b = center(fit[main].astype(float)), ratio * center(fit[aux].astype(float))
    k = a.shape[1]
    proto = np.array([a[a.argmax(1) == i].mean(0) for i in range(k)])
    basis = helmert(k).T  # the zero-sum subspace
    cov = LedoitWolf().fit((a - b) @ basis)
    stats, raw = [], {}
    for t in ["cal", "normal", *ORD, *TAGS]:
        r = data[t]
        x, u = r[main].astype(float), r[aux].astype(float)
        winner = x.argmax(1)
        e, first, _ = segment(x, u, ratio)
        delta = center(x) - ratio * center(u)
        top, rest = split_energy(delta, winner)
        require(np.allclose(e, top + rest), "gap decomposition")
        m = cov.mahalanobis(delta @ basis)
        dist = ((center(x) - proto[winner]) ** 2).mean(1)
        gap = np.sort(x, axis=1)[:, -2:]
        margin = np.maximum(-np.expm1(gap[:, 0] - gap[:, 1]), Q["eps"]) ** 2
        denom = np.maximum(first, Q["eps"])
        raw[t] = {
            KEY: e / denom,
            "top": top,
            "rest": rest,
            "energy": e,
            "top_adjusted": top / denom,
            "rest_adjusted": rest / denom,
            "main_prototype": dist,
            "main_with_margin": dist / margin,
            "mahalanobis": m,
            "mahalanobis_adjusted": m / denom,
        }
        valid = r["success"] if t in TAGS else np.ones(len(e), bool)
        diff = u.argmax(1) != winner
        cut = threshold(raw["cal"][KEY])
        for group, sel in [("all", valid), ("same", valid & ~diff), ("different", valid & diff)]:
            if not sel.any():
                continue
            stats.append(
                dict(
                    main=main,
                    aux=aux,
                    tag=t,
                    group=group,
                    n=sel.sum(),
                    detected=(raw[t][KEY][sel] > cut).sum(),
                    cut=cut,
                    median_top=np.median(top[sel]),
                    median_rest=np.median(rest[sel]),
                    median_e=np.median(e[sel]),
                    median_t=np.median(first[sel]),
                    median_score=np.median(raw[t][KEY][sel]),
                    q95_score=np.quantile(raw[t][KEY][sel], 0.95),
                )
            )
    df, summary = metrics(raw, data)
    return df, summary.reset_index(), stats


def run():
    per_tag, pooled, counts = [], [], []
    for net, auxiliaries in V["pairs"].items():
        data = load_validation(net)
        for aux in auxiliaries:
            df, s, c = diagnose_pair(data, net, aux)
            per_tag.append(df.assign(main=net, aux=aux))
            pooled.append(s.assign(main=net, aux=aux))
            counts.extend(c)
    totals = pd.concat(pooled, ignore_index=True)
    save("ablate", pd.concat(per_tag, ignore_index=True))
    save("ablate_summary", totals)
    save("distribution", pd.DataFrame(counts))
    print(
        (100 * totals.pivot(index=["main", "aux"], columns="method", values="tpr"))
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    run()
