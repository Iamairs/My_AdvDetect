"""Independently reload and re-score a saved CIFAR-100 dynamic-attack run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import IndexedSubset, make_loader
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.artifacts import create_run, finish_run, save_json
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mechanisms.run_mechanisms import context, load_checkpoint, make_detectors


@torch.inference_mode()
def score(detector, dataset, device, batch_size, label):
    values = []
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = torch.stack([row[0] for row in rows]).to(device)
        values.append(detector.score(images, mode="shared").float().cpu())
        if start == 0 or start + batch_size >= len(dataset) or (start + batch_size) % 200 < batch_size:
            print(f"{label} {min(start + batch_size, len(dataset))}/{len(dataset)}", flush=True)
    return torch.cat(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    source = resolve_path(args.run_dir)
    config = load_config(source / "config.yaml")
    result = json.loads((source / "adaptive_metrics.json").read_text(encoding="utf-8"))
    output = create_run(config, "verify-cifar100-dynamic-witnesses")
    try:
        device, data, model, binding = context(config, output)
        detector = make_detectors(model, config, device)["shared"]
        load_checkpoint("shared", detector, config["adaptive_refinement"]["detector_checkpoint"], config, binding)
        detector.cfg["solver_steps"] = int(result["qp_steps"])

        calibration_scores = score(detector, data["dev_threshold"], device,
                                  int(config["adaptive_refinement"]["score_batch_size"]), "calibration")
        calibration = calibrate_threshold(calibration_scores.numpy(), 0.05)
        threshold = float(calibration["threshold"])
        selection = json.loads((source / "sample_selection.json").read_text(encoding="utf-8"))
        ids = [int(v) for v in selection["selected_ids"]]
        batches = [torch.load(path, map_location="cpu", weights_only=True)
                   for path in sorted(source.glob("batch_*.pt"))]
        saved_ids = torch.cat([batch["ids"] for batch in batches]).tolist()
        if saved_ids != ids or len(ids) != len(set(ids)):
            raise ValueError("Saved attack batches do not match the frozen selected-ID manifest")
        originals = torch.cat([batch["originals"] for batch in batches])
        labels = torch.cat([batch["labels"] for batch in batches])
        adversarial = torch.cat([batch["adversarial"] for batch in batches])
        subset = IndexedSubset(data["dev_evaluate"].source, ids, "independent_witness_audit")
        expected_images, expected_labels, expected_ids = next(iter(make_loader(
            subset, {**config, "batch_size": len(ids)})))
        torch.testing.assert_close(originals, expected_images)
        torch.testing.assert_close(labels, expected_labels)
        torch.testing.assert_close(torch.tensor(ids), expected_ids)
        if abs(threshold - float(result["calibration"]["threshold"])) > 1e-6:
            raise AssertionError(f"Recalibrated threshold changed: {threshold}")

        adversarial_data = torch.utils.data.TensorDataset(adversarial, labels, torch.tensor(ids))
        original_data = torch.utils.data.TensorDataset(originals, labels, torch.tensor(ids))
        adv_scores = score(detector, adversarial_data, device, 4, "adversarial witnesses")
        clean_scores = score(detector, original_data, device, 16, "paired clean")
        with torch.inference_mode():
            logits = []
            for start in range(0, len(adversarial), 4):
                logits.append(model(adversarial[start:start + 4].to(device)).cpu())
            predictions = torch.cat(logits).argmax(1)
        linf = (adversarial - originals).flatten(1).abs().amax(1)
        valid = (linf <= float(result["protocol"]["epsilon"]) + 1e-6)
        valid &= adversarial.flatten(1).amin(1).ge(0) & adversarial.flatten(1).amax(1).le(1)
        wrong = predictions.ne(labels)
        accepted = wrong & valid & torch.isfinite(adv_scores) & adv_scores.le(threshold)
        report = {
            "scope": "independent reload and re-score of saved development witnesses",
            "source_run": str(source), "sample_count": len(ids),
            "recomputed_threshold": threshold, "recorded_threshold": result["calibration"]["threshold"],
            "successful_misclassifications": int((wrong & valid).sum()),
            "accepted_misclassifications": int(accepted.sum()),
            "escape_rate": float(accepted.sum() / max(int((wrong & valid).sum()), 1)),
            "max_linf": float(linf.max()), "max_relative_fw_gap": result["batch_traces"][-1]["max_relative_fw_gap"],
            "clean_score_mean": float(clean_scores.mean()), "adversarial_score_mean": float(adv_scores.mean()),
            "score_delta_mean": float((adv_scores - clean_scores).mean()),
            "adv_scores": adv_scores.tolist(), "clean_scores": clean_scores.tolist(),
            "predictions": predictions.tolist(), "labels": labels.tolist(), "ids": ids,
            "all_saved_predictions_recomputed": True,
            "official_test_used": False,
        }
        save_json(output / "independent_witness_audit.json", report)
        save_json(source / "independent_witness_audit.json", {"audit_run": str(output), **report})
        finish_run(output, "complete")
        print(json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(output, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
