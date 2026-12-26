"""Can the class-conditional Gaussian detect pairs that change together? No detector fusion."""

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import helmert
from sklearn.covariance import LedoitWolf

from evaluate055 import load
from path055 import center, scale_on_normal
from report055 import load_validation, align, save
from screen055 import metrics, threshold
from source055 import TAGS, HERE, require
from transfer055 import M, B, pair

J = yaml.safe_load((HERE / "joint.yaml").read_text(encoding="utf-8"))


def features(r, scale):
    k = r[M].shape[1]
    h = helmert(k).T
    x = center(r[M].astype(float)) @ h
    u = scale * center(r[B].astype(float)) @ h
    f = dict(main=x, auxiliary=u, difference=x - u, mean=(x + u) / 2, joint=np.c_[x, u])
    require(list(f) == J["space"], "different features")
    return r[M].argmax(1), f


def fit_models(fit, scale):
    require(J["covariance"] == "ledoit_wolf", "unknown covariance")
    models = {}
    y, views = features(fit, scale)
    views["global_joint"] = views["joint"]
    for key, x in views.items():
        count = fit[M].shape[1]
        if key == "global_joint":
            centroid = np.broadcast_to(x.mean(0), (count, x.shape[1]))
        else:
            centroid = np.array([x[y == i].mean(0) for i in range(count)])
        models[key] = (centroid, LedoitWolf().fit(x - centroid[y]))
    return models


def conditional_distance(delta, model, full):
    """A Gaussian joint distance splits into marginal and conditional distances."""
    k = delta.shape[1] // 2
    h = np.vstack([np.eye(k), np.eye(k)]) / 2
    mean = (delta - model.location_) @ h
    cov = h.T @ model.covariance_ @ h
    marginal = (np.linalg.solve(cov, mean.T).T * mean).sum(1)
    require(np.all(full >= marginal - 1e-7), "negative conditional distance")
    return np.maximum(0, full - marginal)


def run(sample):
    data = load_validation(M)
    f = data["fit"]
    prefix = "joint"
    if sample == "fold0":
        other = load(M, "screen", "normal")
        for name in ["cal", "normal", "external"]:
            require(not set(other["scene"]) & set(data[name]["scene"]), "overlapping folds")
        f = {M: other["z"], B: other["linear_z"]}
        prefix += "_fold0"
    print(sample, len(f[M]))
    scale = scale_on_normal(f[M], f[B])
    stats = fit_models(f, scale)

    def score(r):
        y, views = features(r, scale)
        views["global_joint"] = views["joint"]
        values = {k: model.mahalanobis(views[k] - mu[y]) for k, (mu, model) in stats.items()}
        for k in ("joint", "global_joint"):
            mu, model = stats[k]
            values[k + "_conditional"] = conditional_distance(views[k] - mu[y], model, values[k])
        return values

    raw = {k: score(v) for k, v in data.items()}
    df, s = metrics(raw, data)
    save(prefix, df)
    rows = []
    n = data["normal"]
    for source in J["held_sources"]:
        for t in TAGS[:6]:
            a = pair(source, t)
            j = align(n, a)
            y = a[M].argmax(1)
            keep = a["success"] & (n["pred"][j] == a["label"]) & (y != a["label"])
            agreed = keep & (y == a[B].argmax(1))
            for k, v in score(a).items():
                detected = v > threshold(raw["cal"][k])
                rows.append(
                    dict(
                        method=k,
                        source=source,
                        tag=t,
                        n=keep.sum(),
                        tp=(keep & detected).sum(),
                        tpr=detected[keep].mean(),
                        agreed=agreed.sum(),
                        same_tp=(agreed & detected).sum(),
                    )
                )
    result = pd.DataFrame(rows)
    save(prefix + "_transfer", result)
    combined = s.join(result.groupby(["method", "source"]).tpr.mean().unstack())
    save(prefix + "_summary", combined.reset_index())
    print(
        (
            100
            * combined[
                ["tpr", "six", "cw", "deepfool", "normal", "external", "wrong", *J["held_sources"]]
            ]
        )
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    for name in J["fit_samples"]:
        run(name)
