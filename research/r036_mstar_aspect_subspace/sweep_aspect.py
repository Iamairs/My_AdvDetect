"""Measure the separate effects of aspect matching and local projection."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from evaluate_aspect import (
    CFG,
    CONDITIONS,
    OUT,
    ROOT,
    ROLES,
    circle,
    operating,
    pca_coordinates,
)

SETTINGS = CFG["sweep"]
DEST = ROOT / SETTINGS["output_dir"]
COUNTS = SETTINGS["reference_counts"]
RANKS = SETTINGS["ranks"]
SEEDS = SETTINGS["shuffle_seeds"]


def save_json(name, data):
    (DEST / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def make_splits(labels, scenes):
    indices = [
        test
        for _, test in StratifiedGroupKFold(
            5, shuffle=True, random_state=SETTINGS["split_seed"]
        ).split(labels, labels, scenes)
    ]
    splits = {
        "dev": np.sort(np.concatenate(indices[:2])),
        "cal": np.sort(indices[2]),
        "test": np.sort(np.concatenate(indices[3:])),
    }
    assert sum(map(len, splits.values())) == len(labels)
    assert sum(len(set(scenes[rows])) for rows in splits.values()) == len(set(scenes))
    save_json("split.json", {k: v.tolist() for k, v in splits.items()})
    return splits


def score_model(source, train_angle, test_angle, *, ranks=None, parallel_sigmas=None):
    ranks = RANKS if ranks is None else ranks
    sigmas = [CFG["parallel_sigma"]] if parallel_sigmas is None else parallel_sigmas
    coords = pca_coordinates(source, np.arange(len(train_angle)))
    train = coords["train"]
    labels = source["train_y"]
    angle_grid = CFG["angle_grid"]
    centers = np.arange(0, 360, angle_grid)
    bins = np.rint(test_angle / angle_grid).astype(int) % len(centers)
    groups = {
        c: (train[labels == c], train_angle[labels == c]) for c in np.unique(labels)
    }

    banks = {}
    shuffled = {}
    for c, (features, angles) in groups.items():
        order = np.argsort(circle(centers[:, None], angles), axis=1, kind="stable")
        random_orders = [
            np.argsort(
                circle(
                    centers[:, None],
                    np.random.default_rng(seed + int(c)).permutation(angles),
                ),
                axis=1,
                kind="stable",
            )
            for seed in SEEDS
        ]
        for k in COUNTS:
            idx = order[:, :k]
            banks[c, k] = []
            for b, rows in enumerate(idx):
                refs = features[rows]
                mean = refs.mean(0)
                _, singular, axes = np.linalg.svd(refs - mean, full_matrices=False)
                rank = max(ranks)
                banks[c, k].append(
                    (mean, axes[:rank], singular[:rank] / np.sqrt(k - 1), angles[rows])
                )
            shuffled[c, k] = np.array(
                [features[perm[:, :k]].mean(1) for perm in random_orders]
            )

    results = {}
    for role in ROLES:
        predictions = source[f"{role}_prediction"]
        x = coords[role]
        packed = np.empty((len(x), len(COUNTS), len(ranks), len(sigmas)))
        control = np.empty((len(x), len(COUNTS), len(SEEDS)))
        coverage = np.empty((len(x), len(COUNTS)))
        for c, b in np.unique(np.column_stack((predictions, bins)), axis=0):
            mask = (predictions == c) & (bins == b)
            for ki, k in enumerate(COUNTS):
                mean, axes, sigma, reference_angles = banks[c, k][b]
                delta = x[mask] - mean
                total = (delta**2).sum(1)
                q = delta @ axes.T
                parallel = np.abs(q)
                for ri, rank in enumerate(ranks):
                    orthogonal = np.maximum(total - (q[:, :rank] ** 2).sum(1), 0)
                    for si, multiple in enumerate(sigmas):
                        if multiple == 0:
                            score = total
                        elif np.isinf(multiple):
                            score = orthogonal
                        else:
                            excess = np.maximum(
                                parallel[:, :rank] - multiple * sigma[:rank], 0
                            )
                            score = orthogonal + (excess**2).sum(1)
                        packed[mask, ki, ri, si] = score / x.shape[1]
                differences = x[mask, None, :] - shuffled[c, k][None, :, b, :]
                control[mask, ki, :] = (differences**2).mean(2)
                coverage[mask, ki] = circle(
                    test_angle[mask, None], reference_angles
                ).max(1)
        results[role] = (
            packed[..., 0] if parallel_sigmas is None else packed,
            control,
            coverage,
        )
    return results


def rows_for(model, name, scores, data, indices, calibration):
    for kind, k, col in [
        *product(["aspect"], COUNTS, RANKS),
        *product(["shuffled"], COUNTS, SEEDS),
    ]:
        ki = COUNTS.index(k)
        options = RANKS if kind == "aspect" else SEEDS
        vi = options.index(col)
        channel = 0 if kind == "aspect" else 1
        clean = scores["normal"][channel][:, ki, vi]
        for role in CONDITIONS:
            positives = indices[data[f"{role}_success"][indices]]
            positive = scores[role][channel][positives, ki, vi]
            row = operating(clean[indices], positive, clean[calibration])
            yield dict(
                model=model,
                split=name,
                reference=kind,
                k=k,
                rank=col if kind == "aspect" else 0,
                shuffle_seed=col if kind == "shuffled" else 0,
                condition=role,
                **row,
            )


def lock_choices(dev):
    order = ["tpr", "auc", "k", "rank"]
    choices = (
        dev.groupby(["k", "rank"], as_index=False)[["auc", "tpr"]]
        .mean()
        .sort_values(order, ascending=[False, False, True, True])
    )
    return {
        name: {key: int(row[key]) for key in ("k", "rank")}
        for name, row in [
            ("all", choices.iloc[0]),
            ("distance_only", choices[choices["rank"] == 0].iloc[0]),
            ("projection_only", choices[choices["rank"] > 0].iloc[0]),
        ]
    }


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    meta = json.loads((OUT / "角度元数据.json").read_text(encoding="utf-8"))
    label = np.array([row["label"] for row in meta["test"]])
    scenes = np.array([row["scene"] for row in meta["test"]])
    splits = make_splits(label, scenes)
    train_angle = np.array([row["angle"] for row in meta["train"]])
    test_angle = np.array([row["angle"] for row in meta["test"]])
    coverage, results, choices = [], [], {}
    with threadpool_limits(limits=2):
        for model in CFG["models"]:
            with np.load(OUT / f"{model}_features.npz") as source:
                data = dict(source)
            np.testing.assert_array_equal(data["test_y"], label)
            scores = score_model(data, train_angle, test_angle)
            dev = pd.DataFrame(
                rows_for(model, "dev", scores, data, splits["dev"], splits["cal"])
            )
            choices[model] = lock_choices(dev[dev.reference == "aspect"])
            save_json("开发集锁定配置.json", choices)
            results.extend(dev.to_dict("records"))
            results.extend(
                rows_for(model, "test", scores, data, splits["test"], splits["cal"])
            )
            for split, indices in splits.items():
                for ki, k in enumerate(COUNTS):
                    for role in ROLES:
                        subset = (
                            indices
                            if role == "normal"
                            else indices[data[f"{role}_success"][indices]]
                        )
                        values = scores[role][2][subset, ki]
                        coverage.append(
                            dict(
                                model=model,
                                split=split,
                                role=role,
                                k=k,
                                n=len(values),
                                median=np.median(values),
                                p95=np.quantile(values, 0.95),
                                max_angle=np.max(values),
                                within_20=np.mean(values <= 20),
                                within_45=np.mean(values <= 45),
                            )
                        )
            print(model, choices[model], flush=True)
    table = pd.DataFrame(results)
    table.to_csv(DEST / "逐攻击指标.csv", index=False, encoding="utf-8-sig")
    table.groupby(["model", "split", "reference", "k", "rank"], as_index=False)[
        ["auc", "tpr", "observed_fpr", "frozen_fpr", "frozen_tpr"]
    ].mean().to_csv(DEST / "配置均值.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coverage).to_csv(
        DEST / "参考角度覆盖.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-extension", action="store_true")
    if parser.parse_args().rank_extension:
        extension = SETTINGS["rank_extension"]
        DEST = ROOT / extension["output_dir"]
        RANKS = extension["ranks"]
    main()
