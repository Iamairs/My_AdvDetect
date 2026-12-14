"""Compare alternatives that receive the same class, features and angle metadata."""

import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.covariance import oas
from threadpoolctl import threadpool_limits

from evaluate_aspect import CFG, OUT, ROLES, circle, pca_coordinates


def covariance_fit(features):
    covariance, _ = oas(features)
    return features.mean(0), cho_factor(covariance, lower=True)


def mahalanobis(query, mean, factor):
    delta = query - mean
    whitened = cho_solve(factor, delta.T).T
    return np.einsum("ij,ij->i", delta, whitened) / query.shape[1]


def local_score(
    train, labels, train_angle, query, cls, test_angle, global_fit, local_fit
):
    bins = np.rint(test_angle / CFG["angle_grid"]).astype(int) % (
        360 // CFG["angle_grid"]
    )
    result = {
        k: np.empty(len(query)) for k in ("angle_knn", "angle_oas_md", "global_oas_md")
    }
    for c, b in np.unique(np.column_stack((cls, bins)), axis=0):
        take = (cls == c) & (bins == b)
        if (c, b) not in local_fit:
            center = b * CFG["angle_grid"]
            candidates = np.flatnonzero(labels == c)
            order = np.argsort(circle(center, train_angle[candidates]), kind="stable")
            references = train[candidates[order[: CFG["reference_count"]]]]
            local_fit[c, b] = (references, *covariance_fit(references))
        references, mean, factor = local_fit[c, b]
        nearest_count = CFG["retrieval_count"]
        distances = cdist(query[take], references, metric="sqeuclidean")
        nearest = np.partition(distances, nearest_count - 1, axis=1)[:, :nearest_count]
        result["angle_knn"][take] = nearest.mean(1) / query.shape[1]
        result["angle_oas_md"][take] = mahalanobis(query[take], mean, factor)
        result["global_oas_md"][take] = mahalanobis(query[take], *global_fit[c])
    return result


def main():
    meta = json.loads((OUT / "角度元数据.json").read_text(encoding="utf-8"))
    train_angle = np.array([r["angle"] for r in meta["train"]])
    test_angle = np.array([r["angle"] for r in meta["test"]])
    with threadpool_limits(limits=2):
        for model in CFG["models"]:
            with np.load(OUT / f"{model}_features.npz") as source:
                features = pca_coordinates(source, np.arange(len(train_angle)))
                train = features["train"]
                train_labels = source["train_y"]
                global_fit = {
                    c: covariance_fit(train[train_labels == c])
                    for c in np.unique(train_labels)
                }
                local_fit = {}
                scores = {}
                for role in ROLES:
                    pred = source[f"{role}_prediction"]
                    vals = local_score(
                        train,
                        train_labels,
                        train_angle,
                        features[role],
                        pred,
                        test_angle,
                        global_fit,
                        local_fit,
                    )
                    logits = source[f"{role}_logits"].astype(np.float64)
                    logsum = logsumexp(logits, axis=1)
                    vals["msp"] = -np.exp(logits.max(axis=1) - logsum)
                    vals["energy"] = -logsum
                    scores.update({f"{key}_{role}": vals[key] for key in vals})
            np.savez_compressed(OUT / f"{model}_matched_baseline_scores.npz", **scores)
            print(model, "done", flush=True)


if __name__ == "__main__":
    main()
