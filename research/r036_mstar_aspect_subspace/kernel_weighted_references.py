"""Evaluate aspect-weighted references and an angle trend on fixed MSTAR caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from evaluate_aspect import circle
from replay_linear import ROOT, calibrate_threshold, empirical_tpr, run as replay_run

STUDY = Path(__file__).resolve().parent
CONFIG = yaml.safe_load(
    (STUDY / "kernel_weighted_references.yaml").read_text(encoding="utf-8")
)
OUTPUT = ROOT / CONFIG["output_dir"]
FEATURE_DIR = OUTPUT / "features"
CONDITIONS = CONFIG["conditions"]
ROLES = ["cal", "normal", *CONDITIONS]
BANDWIDTHS = CONFIG["kernel_bandwidth_degrees"]
FPR = CONFIG["target_fpr"]
BASELINES = dict(A1="Aspect-Distance", A2="Aspect-Orthogonal", A3="Aspect-Subspace")
SHAM_NAMES = [f"shuffled_sign_{seed}" for seed in CONFIG["shuffle_sign_seeds"]]
VARIANTS = [
    "weighted_distance",
    "weighted_center",
    "weighted_perp",
    "weighted_parallel",
    "trend_distance",
    "trend_center",
    "trend_basis",
    "trend_perp",
    *SHAM_NAMES,
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract():
    import torch

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for model, settings in CONFIG["models"].items():
        feature_path = FEATURE_DIR / f"{model}_features.npz"
        score_path = OUTPUT / f"{model}_scores.npz"
        if feature_path.is_file() and score_path.is_file():
            continue
        benchmark = ROOT / settings["benchmark"]
        config = read(benchmark / settings["stage"] / "evaluation_config.json")
        if config["conditions"] != CONDITIONS:
            raise ValueError(f"{model}: unexpected cached conditions")
        baseline = pd.read_csv(benchmark / "completed_detection.csv")
        baseline = baseline[
            (baseline.variant == "linear")
            & (baseline.status == "complete")
            & (baseline.backbone == model)
        ]
        print(f"{model}: extracting archived features on {device}", flush=True)
        replay_run(
            model,
            settings,
            baseline,
            device,
            benchmark=benchmark,
            destination=OUTPUT,
            seeds=[101],
            features_output=feature_path,
        )


def angle_trend(centered, offset, weights):
    angle_center = weights @ offset
    angle = offset - angle_center
    coefficient = ((weights * angle) @ centered) / max(weights @ (angle**2), 1e-8)
    detrended = centered - angle[:, None] * coefficient
    _, _, basis = np.linalg.svd(
        np.sqrt(weights[:, None]) * detrended, full_matrices=False
    )
    return angle_center * coefficient, basis[: CONFIG["subspace_rank"]].T


def local_model(ref, offset, bandwidth, shuffle_signs):
    exponent = -0.5 * (offset / bandwidth) ** 2
    weights = np.exp(exponent - exponent.max())
    weights /= weights.sum()
    center = weights @ ref
    centered = ref - center
    weighted = np.sqrt(weights[:, None])
    _, singular, basis = np.linalg.svd(weighted * centered, full_matrices=False)
    degrees_of_freedom = 1 - weights @ weights

    # Regress each feature on signed angular displacement. The intercept predicts the
    # normal feature at the query angle, and PCA models variation after removing the trend.
    shift, corrected_basis = angle_trend(centered, offset, weights)
    sham_basis = [
        angle_trend(centered, np.abs(offset) * signs, weights)[1]
        for signs in shuffle_signs
    ]
    rank = CONFIG["subspace_rank"]
    return (
        center,
        basis[:rank].T,
        singular[:rank] / np.sqrt(degrees_of_freedom),
        center - shift,
        corrected_basis,
        (
            1 / (weights @ weights),
            weights @ np.abs(offset),
            np.abs(offset).max(),
            weights @ offset,
        ),
        sham_basis,
    )


def score_variants(features, archive):
    grid = CONFIG["angle_grid_degrees"]
    count = CONFIG["reference_count"]
    rank = CONFIG["subspace_rank"]
    n_columns = features["train"].shape[1]
    scores = {
        key: {role: archive[f"{role}_{method}"] for role in ROLES}
        for key, method in BASELINES.items()
    }
    diagnostics = {}
    bins = {
        role: np.rint(
            features["cal_angle" if role == "cal" else "normal_angle"] / grid
        ).astype(int)
        % (360 // grid)
        for role in ROLES
    }
    for bandwidth in [np.inf, *BANDWIDTHS]:
        outputs = {name: {} for name in VARIANTS}
        coverage = {}
        neighborhoods = {}
        for role in ROLES:
            x, pred, angle_bins = (
                features[role],
                features[f"{role}_prediction"],
                bins[role],
            )
            result = np.empty((len(x), len(VARIANTS)))
            gaps = np.empty((len(x), 4))
            for c, b in np.unique(np.column_stack([pred, angle_bins]), axis=0):
                mask = (pred == c) & (angle_bins == b)
                if (c, b) not in neighborhoods:
                    same_class = features["train_y"] == c
                    angles = features["train_angle"][same_class]
                    offset = (angles - b * grid + 180) % 360 - 180
                    ix = np.argsort(circle(angles, b * grid), kind="stable")[:count]
                    ref = features["train"][same_class][ix]
                    _, _, equal_basis = np.linalg.svd(
                        ref - ref.mean(0), full_matrices=False
                    )
                    signs = [
                        np.random.default_rng([seed, int(c), int(b)]).choice(
                            [-1, 1], len(ix)
                        )
                        for seed in CONFIG["shuffle_sign_seeds"]
                    ]
                    neighborhoods[c, b] = (
                        *local_model(ref, offset[ix], bandwidth, signs),
                        equal_basis[:rank].T,
                    )
                (
                    center,
                    basis,
                    sigma,
                    trend_center,
                    trend_basis,
                    gap,
                    sham_basis,
                    equal_basis,
                ) = neighborhoods[c, b]
                delta = x[mask] - center
                trend_delta = x[mask] - trend_center
                energy = np.sum(delta**2, axis=1)
                proj = delta @ basis
                perp = np.maximum(energy - np.sum(proj**2, axis=1), 0)
                excess = np.maximum(np.abs(proj) - CONFIG["parallel_sigma"] * sigma, 0)
                trend_energy = np.sum(trend_delta**2, axis=1)
                result[mask] = (
                    np.column_stack(
                        [
                            energy,
                            np.maximum(
                                energy - np.sum((delta @ equal_basis) ** 2, axis=1), 0
                            ),
                            perp,
                            perp + np.sum(excess**2, axis=1),
                            trend_energy,
                            np.maximum(
                                trend_energy
                                - np.sum((trend_delta @ basis) ** 2, axis=1),
                                0,
                            ),
                            np.maximum(
                                energy - np.sum((delta @ trend_basis) ** 2, axis=1), 0
                            ),
                            np.maximum(
                                trend_energy
                                - np.sum((trend_delta @ trend_basis) ** 2, axis=1),
                                0,
                            ),
                            *(
                                np.maximum(
                                    energy - np.sum((delta @ sham) ** 2, axis=1), 0
                                )
                                for sham in sham_basis
                            ),
                        ]
                    )
                    / n_columns
                )
                gaps[mask] = gap
            for name, values in zip(VARIANTS, result.T, strict=True):
                outputs[name][role] = values
            coverage[role] = gaps

        if np.isinf(bandwidth):
            for role in ROLES:
                for variant, baseline in zip(
                    ("weighted_distance", "weighted_perp", "weighted_parallel"),
                    BASELINES,
                ):
                    np.testing.assert_allclose(
                        outputs[variant][role], scores[baseline][role], atol=1e-10
                    )
        else:
            scores.update(
                {(name, bandwidth): values for name, values in outputs.items()}
            )
        diagnostics[bandwidth] = coverage
    return scores, diagnostics


def matched(clean, positive):
    return empirical_tpr(clean, positive, FPR)


def auc(clean, positive):
    truth = np.r_[np.zeros(len(clean)), np.ones(len(positive))]
    return roc_auc_score(truth, np.r_[clean, positive])


def metrics(scores, ids, correct, success, condition):
    clean = scores["normal"][ids]
    positive = scores[condition][ids]
    clean_correct = clean[correct[ids]]
    successful = positive[success[condition][ids]]
    cutoff = calibrate_threshold(scores["cal"], FPR)["threshold"]
    return dict(
        n_clean=len(clean),
        n_clean_correct=len(clean_correct),
        n_success=len(successful),
        auroc=auc(clean_correct, successful),
        tpr_at_5pct=matched(clean_correct, successful),
        auroc_all=auc(clean, positive),
        frozen_fpr=np.mean(clean > cutoff),
        frozen_tpr_success=np.mean(successful > cutoff),
        frozen_tpr_all=np.mean(positive > cutoff),
    )


def select_bandwidth(scores, ids, correct, success):
    ranking = []
    for bandwidth in BANDWIDTHS:
        candidate = scores["weighted_perp", bandwidth]
        clean = candidate["normal"][ids][correct[ids]]
        tpr = np.mean(
            [matched(clean, candidate[c][ids][success[c][ids]]) for c in CONDITIONS]
        )
        ranking.append((tpr, bandwidth))
    return ranking


def evaluate(model, folds, metadata):
    with (
        np.load(FEATURE_DIR / f"{model}_features.npz", allow_pickle=False) as archive,
        np.load(OUTPUT / f"{model}_scores.npz", allow_pickle=False) as originals,
    ):
        features = dict(archive)
        rows = metadata["test"]
        np.testing.assert_array_equal(
            features["test_paths"], [row["path"] for row in rows]
        )
        np.testing.assert_array_equal(
            features["normal_y"], [row["label"] for row in rows]
        )
        np.testing.assert_allclose(
            features["normal_angle"], [row["angle"] for row in rows], atol=1e-9
        )
        scores, coverage = score_variants(features, originals)

    labels = features["normal_y"]
    correct = features["normal_prediction"] == labels
    success = {
        condition: correct & (features[f"{condition}_prediction"] != labels)
        for condition in CONDITIONS
    }
    results, choices, references, flips, in_domain = [], [], [], [], []
    for fold, (dev, test) in enumerate(folds, 1):
        # Use the bandwidth selected for the weighted perpendicular score for all ablations.
        ranking = select_bandwidth(scores, dev, correct, success)
        _, selected = max(ranking)
        choices.extend(
            dict(
                model=model,
                fold=fold,
                bandwidth=bandwidth,
                dev_tpr=tpr,
                selected=bandwidth == selected,
            )
            for tpr, bandwidth in ranking
        )
        chosen = {name: scores[name] for name in BASELINES}
        chosen.update({name: scores[name, selected] for name in VARIANTS})
        for name, values in chosen.items():
            for condition in CONDITIONS:
                results.append(
                    dict(
                        model=model,
                        fold=fold,
                        method=name,
                        bandwidth=selected,
                        condition=condition,
                        **metrics(values, test, correct, success, condition),
                    )
                )

        # Separate development, target-depression calibration and evaluation images.
        cal15 = folds[fold % len(folds)][1]
        dev15 = np.setdiff1d(dev, cal15)
        _, selected15 = max(select_bandwidth(scores, dev15, correct, success))
        for name, values in {
            "A2": scores["A2"],
            "weighted_perp": scores["weighted_perp", selected15],
            "trend_basis": scores["trend_basis", selected15],
            "trend_perp": scores["trend_perp", selected15],
        }.items():
            cutoff = calibrate_threshold(values["normal"][cal15], FPR)["threshold"]
            clean_alarm = values["normal"][test] > cutoff
            for condition in CONDITIONS:
                keep = test[success[condition][test]]
                in_domain.append(
                    dict(
                        model=model,
                        fold=fold,
                        method=name,
                        condition=condition,
                        bandwidth=selected15,
                        n_dev=len(dev15),
                        n_cal=len(cal15),
                        n_test=len(test),
                        n_success=len(keep),
                        clean_fpr=clean_alarm.mean(),
                        successful_tpr=np.mean(values[condition][keep] > cutoff),
                    )
                )
        for condition in CONDITIONS:
            for before, after in [
                ("A2", "weighted_perp"),
                ("A2", "trend_perp"),
                ("weighted_perp", "trend_perp"),
            ]:
                reports = []
                for name in (before, after):
                    values = chosen[name]
                    clean = np.sort(values["normal"][test][correct[test]])
                    cutoff = clean[len(clean) - int(FPR * len(clean)) - 1]
                    reports.append(
                        values[condition][test][success[condition][test]] > cutoff
                    )
                old, new = reports
                flips.append(
                    dict(
                        model=model,
                        fold=fold,
                        condition=condition,
                        before=before,
                        after=after,
                        n_success=len(old),
                        gained=int((new & ~old).sum()),
                        lost=int((old & ~new).sum()),
                    )
                )
        for bandwidth in [np.inf, selected]:
            for role in ["normal", *CONDITIONS]:
                keep = correct[test] if role == "normal" else success[role][test]
                effective, average_gap, furthest, signed_center = coverage[bandwidth][
                    role
                ][test][keep].T
                references.append(
                    dict(
                        model=model,
                        fold=fold,
                        role=role,
                        bandwidth=bandwidth,
                        effective_n_median=np.median(effective),
                        effective_n_p10=np.quantile(effective, 0.1),
                        weighted_gap_median=np.median(average_gap),
                        farthest_gap_p95=np.quantile(furthest, 0.95),
                        median_absolute_center_offset=np.median(np.abs(signed_center)),
                    )
                )
    return results, choices, references, flips, in_domain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract", action="store_true", help="extract features from fixed caches"
    )
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.extract:
        extract()
    metadata = read(ROOT / CONFIG["metadata"])
    labels = np.array([row["label"] for row in metadata["test"]])
    scenes = np.array([row["scene"] for row in metadata["test"]])
    folds = list(
        StratifiedKFold(
            n_splits=3, shuffle=True, random_state=CONFIG["split_seed"]
        ).split(np.zeros(len(labels)), labels)
    )
    splits = []
    for fold, (dev, test) in enumerate(folds, 1):
        splits.append(
            dict(
                fold=fold,
                n_dev=len(dev),
                n_test=len(test),
                n_shared_scenes=len(set(scenes[dev]) & set(scenes[test])),
            )
        )
    np.savez_compressed(
        OUTPUT / "folds.npz",
        **{f"fold_{i}": test for i, (_, test) in enumerate(folds, 1)},
    )
    all_metrics, all_choices, all_references, all_flips, all_in_domain = (
        [],
        [],
        [],
        [],
        [],
    )
    with threadpool_limits(limits=2):
        for model in CONFIG["models"]:
            metrics_rows, choices, references, flips, in_domain = evaluate(
                model, folds, metadata
            )
            all_metrics.extend(metrics_rows)
            all_choices.extend(choices)
            all_references.extend(references)
            all_flips.extend(flips)
            all_in_domain.extend(in_domain)
            print(f"{model}: completed all folds", flush=True)
    table = pd.DataFrame(all_metrics)
    columns = [
        "auroc",
        "tpr_at_5pct",
        "auroc_all",
        "frozen_fpr",
        "frozen_tpr_success",
        "frozen_tpr_all",
    ]
    for filename, frame in {
        "留出集逐折逐攻击指标.csv": table,
        "逐攻击均值.csv": table.groupby(
            ["model", "method", "condition"], as_index=False
        )[columns].mean(),
        "均值汇总.csv": table.groupby(["model", "method"], as_index=False)[
            columns
        ].mean(),
        "开发集方位带宽选择.csv": pd.DataFrame(all_choices),
        "参考权重诊断.csv": pd.DataFrame(all_references),
        "报警翻转计数.csv": pd.DataFrame(all_flips),
        "15度独立校准逐折逐攻击.csv": pd.DataFrame(all_in_domain),
        "场景划分.csv": pd.DataFrame(splits),
    }.items():
        frame.to_csv(OUTPUT / filename, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
