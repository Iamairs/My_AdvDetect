"""Disjoint target-domain clean calibration/evaluation split from cached scores."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
from advdetect.utils.artifacts import save_json, stable_hash
from advdetect.utils.config import resolve_path


def main(run_dir: Path, fraction: float, target_fpr: float, seed: int) -> None:
    source = json.loads((run_dir / "per_split_scores.json").read_text(encoding="utf-8"))["test"]
    scores = np.asarray(source["scores"], dtype=np.float64)
    labels = np.asarray(source["labels"], dtype=np.int64)
    predictions = np.asarray(source["clean_prediction"], dtype=np.int64)
    ids = np.asarray(source["ids"], dtype=np.int64)
    if not 0 < fraction < 1 or not 0 < target_fpr < 1:
        raise ValueError("fraction and target_fpr must lie in (0,1)")
    rng = np.random.default_rng(seed)
    calibration, evaluation = [], []
    for label in np.unique(labels):
        group = np.flatnonzero(labels == label)
        rng.shuffle(group)
        count = max(1, min(len(group) - 1, round(len(group) * fraction)))
        calibration.extend(group[:count].tolist())
        evaluation.extend(group[count:].tolist())
    calibration = np.asarray(sorted(calibration), dtype=np.int64)
    evaluation = np.asarray(sorted(evaluation), dtype=np.int64)
    threshold = float(np.quantile(scores[calibration], 1.0 - target_fpr, method="higher"))
    reject = scores > threshold
    clean_correct = predictions == labels
    report = {
        "scope": "exploratory target-domain calibration; evaluation subset is disjoint but this source dataset was already inspected during method iteration",
        "source": "cached clean scores on the held-out test partition; no detector fitting or hyperparameter selection",
        "seed": seed, "calibration_fraction_per_class": fraction,
        "target_fpr": target_fpr, "threshold": threshold,
        "calibration_ids": ids[calibration].tolist(),
        "evaluation_ids": ids[evaluation].tolist(),
        "calibration_count": int(len(calibration)), "evaluation_count": int(len(evaluation)),
        "calibration_id_sha256": stable_hash(ids[calibration].tolist()),
        "evaluation_id_sha256": stable_hash(ids[evaluation].tolist()),
        "class_calibration_counts": {
            str(int(label)): int(np.sum(labels[calibration] == label)) for label in np.unique(labels)
        },
        "observed_calibration_fpr": float(reject[calibration].mean()),
        "evaluation_fpr_all": float(reject[evaluation].mean()),
        "evaluation_clean_correct": int(clean_correct[evaluation].sum()),
        "evaluation_fpr_clean_correct": float(reject[evaluation][clean_correct[evaluation]].mean()),
        "classifier_clean_accuracy_evaluation": float(clean_correct[evaluation].mean()),
    }
    path = run_dir / "target_domain_calibration.json"
    save_json(path, report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"calibration_ids", "evaluation_ids"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    main(resolve_path(args.run_dir), args.calibration_fraction, args.target_fpr, args.seed)
