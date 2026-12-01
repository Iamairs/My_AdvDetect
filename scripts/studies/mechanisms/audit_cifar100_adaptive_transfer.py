"""Transfer saved CIFAR-100 adaptive witnesses to LR and JAD detectors."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.detectors.baselines.lr import LayerRegressionDetector
from advdetect.detectors.proposed.jad import JADDetector
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json, seed_everything
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mechanisms.run_mechanisms import context


@torch.inference_mode()
def collect_scores(detector, dataset, batch_size, device, name):
    scores, logits, labels, ids = [], [], [], []
    started = time.perf_counter()
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = torch.stack([row[0] for row in rows]).to(device)
        y = torch.as_tensor([int(row[1]) for row in rows], device=device)
        sample_ids = torch.as_tensor([int(row[2]) for row in rows])
        if name == "lr":
            value = detector.score(images)
            prediction = detector.model(images).argmax(1)
        else:
            prediction_logits = detector.model(images)
            value = detector.score(images)
            prediction = prediction_logits.argmax(1)
        scores.append(value.float().cpu())
        logits.append(prediction.cpu())
        labels.append(y.cpu())
        ids.append(sample_ids)
        if (start // batch_size) % 50 == 0:
            print(f"{name}: {min(start + len(rows), len(dataset))}/{len(dataset)} "
                  f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
    return {"scores": torch.cat(scores), "predictions": torch.cat(logits),
            "labels": torch.cat(labels), "ids": torch.cat(ids)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/cifar100_resnet50_adaptive_refinement.yaml")
    parser.add_argument("--source-run", default="outputs/mechanisms/20261104_030847_mechanisms-cifar100-dynamic-adaptive_b9d3c6")
    args = parser.parse_args()
    config = load_config(args.config)
    directory = create_run(config, "mechanisms-cifar100-adaptive-transfer-audit")
    print(f"RUN_DIRECTORY={directory}", flush=True)
    try:
        seed_everything(int(config["seed"]))
        device, data, model, _ = context(config, directory)
        source_run = resolve_path(args.source_run)
        source_metrics = json.loads((source_run / "adaptive_metrics.json").read_text(encoding="utf-8"))
        source_data = torch.load(source_run / "calibration_clean_scores.pt", map_location="cpu", weights_only=True)
        source_selection = json.loads((source_run / "sample_selection.json").read_text(encoding="utf-8"))
        ids = [int(v) for v in source_selection["selected_ids"]]
        batches = [torch.load(path, map_location="cpu", weights_only=True)
                   for path in sorted(source_run.glob("batch_*.pt"))]
        if len(batches) != 16 or any("adversarial" not in batch for batch in batches):
            raise ValueError("Source run does not contain all 64 completed adaptive witnesses")
        originals = torch.cat([batch["originals"] for batch in batches])
        adversarial = torch.cat([batch["adversarial"] for batch in batches])
        labels = torch.cat([batch["labels"] for batch in batches])
        batch_ids = torch.cat([batch["ids"] for batch in batches])
        if batch_ids.tolist() != ids or len(set(ids)) != 64:
            raise ValueError("Saved adaptive witness IDs are incomplete or misaligned")

        evaluation = data["dev_evaluate"]
        if evaluation.indices[:len(ids)] == ids:
            pass
        elif set(ids).issubset(set(evaluation.indices)):
            order = {sample_id: i for i, sample_id in enumerate(evaluation.indices)}
            positions = [order[sample_id] for sample_id in ids]
        else:
            raise ValueError("Adaptive witness IDs are outside the frozen development evaluation split")
        if "positions" not in locals():
            positions = list(range(len(ids)))
        cache_ids = json.loads((source_run / "splits.json").read_text(encoding="utf-8"))["splits"]["dev_evaluate"]["indices"]
        cache_order = {sample_id: i for i, sample_id in enumerate(cache_ids)}
        cache_positions = torch.tensor([cache_order[sample_id] for sample_id in ids])

        lr_payload = torch.load(resolve_path("checkpoints/detectors/20261024_193951_fit-detector_d8ab72/detector.pt"),
                                map_location="cpu", weights_only=True)
        lr_config = load_config("configs/detectors/baselines/lr/lr_resnet50_cifar100.yaml")["detector"]
        lr = LayerRegressionDetector(model, lr_config, device)
        if lr_payload["binding"]["classifier_sha256"] != source_metrics.get("protocol", {}).get("classifier_sha256",
                json.loads((source_run / "classifier.json").read_text(encoding="utf-8"))["sha256"]):
            raise ValueError("LR checkpoint classifier hash differs from the adaptive source classifier")
        lr.restore(lr_payload["state"])

        jad_config = load_config("configs/detectors/proposed/jad/jad_resnet50_cifar100.yaml")["detector"]
        jad = JADDetector(model, jad_config, device)
        candidate_data = torch.utils.data.TensorDataset(originals, labels, batch_ids)
        adversarial_data = torch.utils.data.TensorDataset(adversarial, labels, batch_ids)

        reports = {}
        transfer_payload = {}
        for name, detector in (("lr", lr), ("jad", jad)):
            calibration_scores = collect_scores(detector, data["dev_threshold"], 4, device, name)["scores"].numpy()
            calibration = calibrate_threshold(calibration_scores, 0.05)
            clean = collect_scores(detector, candidate_data, 4, device, name)
            adv = collect_scores(detector, adversarial_data, 4, device, name)
            if not torch.equal(clean["ids"], adv["ids"]) or not torch.equal(clean["labels"], adv["labels"]):
                raise ValueError(f"{name} clean/adversarial witness pairing differs")
            original_positions = torch.tensor(positions)
            source_clean_scores = source_data["clean_scores"][cache_positions].numpy()
            metrics = detection_metrics(clean["scores"].numpy(), adv["scores"].numpy(),
                                        clean["predictions"].numpy(), adv["predictions"].numpy(),
                                        labels.numpy(), calibration)
            reports[name] = {
                "scope": "transfer-only; adversarial candidates were optimized against shared-reference, not this detector",
                "calibration": calibration,
                "metrics": metrics,
                "clean_score_mean": float(clean["scores"].mean()),
                "adversarial_score_mean": float(adv["scores"].mean()),
                "paired_score_delta_mean": float((adv["scores"] - clean["scores"]).mean()),
                "accepted_adaptive_witnesses": int((adv["scores"] <= float(calibration["threshold"])).sum()),
                "count": len(ids),
                "source_shared_clean_score_mean": float(source_clean_scores.mean()),
            }
            if name == "lr":
                transfer_payload["lr_calibration_scores"] = calibration_scores
                transfer_payload["lr_clean_scores"] = clean["scores"].numpy()
                transfer_payload["lr_adv_scores"] = adv["scores"].numpy()
                transfer_payload["predictions"] = clean["predictions"].numpy()

        shared_cal = source_data["cal_scores"].numpy()
        shared_mean, shared_std = float(shared_cal.mean()), max(float(shared_cal.std()), 1e-8)
        lr_cal = transfer_payload["lr_calibration_scores"]
        lr_mean, lr_std = float(lr_cal.mean()), max(float(lr_cal.std()), 1e-8)
        shared_cal_z = (shared_cal - shared_mean) / shared_std
        lr_cal_z = (lr_cal - lr_mean) / lr_std
        fused_calibration = calibrate_threshold(np.maximum(shared_cal_z, lr_cal_z), 0.05)
        shared_clean = source_data["clean_scores"][cache_positions].numpy()
        shared_adv = torch.cat([batch["scores"] for batch in batches]).numpy()
        lr_clean = transfer_payload["lr_clean_scores"]
        lr_adv = transfer_payload["lr_adv_scores"]
        fused_clean = np.maximum((shared_clean - shared_mean) / shared_std,
                                 (lr_clean - lr_mean) / lr_std)
        fused_adv = np.maximum((shared_adv - shared_mean) / shared_std,
                               (lr_adv - lr_mean) / lr_std)
        fused_predictions = transfer_payload["predictions"]
        fused_metrics = detection_metrics(fused_clean, fused_adv, fused_predictions,
                                          torch.cat([batch["logits"].argmax(1) for batch in batches]).numpy(),
                                          labels.numpy(), fused_calibration)
        reports["shared_plus_lr_max_z"] = {
            "scope": "transfer-only; max of separately standardized shared-reference and LR scores; both standardized on the same dev_threshold split",
            "calibration": fused_calibration,
            "metrics": fused_metrics,
            "accepted_adaptive_witnesses": int((fused_adv <= float(fused_calibration["threshold"])).sum()),
            "component_standardization": {
                "shared_mean": shared_mean, "shared_std": shared_std,
                "lr_mean": lr_mean, "lr_std": lr_std,
            },
        }
        shared_bonf = calibrate_threshold(shared_cal, 0.025)
        lr_bonf = calibrate_threshold(lr_cal, 0.025)
        bonf_cal_score = np.maximum((shared_cal - float(shared_bonf["threshold"])) /
                                    shared_bonf["score_scale"],
                                    (lr_cal - float(lr_bonf["threshold"])) /
                                    lr_bonf["score_scale"])
        bonf_clean_score = np.maximum((shared_clean - float(shared_bonf["threshold"])) /
                                      shared_bonf["score_scale"],
                                      (lr_clean - float(lr_bonf["threshold"])) /
                                      lr_bonf["score_scale"])
        bonf_adv_score = np.maximum((shared_adv - float(shared_bonf["threshold"])) /
                                    shared_bonf["score_scale"],
                                    (lr_adv - float(lr_bonf["threshold"])) /
                                    lr_bonf["score_scale"])
        bonf_calibration = {
            "threshold": 0.0, "target_fpr": 0.05,
            "component_thresholds": {"shared": shared_bonf, "lr": lr_bonf},
            "empirical_calibration_fpr": float((bonf_cal_score > 0).mean()),
            "reject_rule": "reject if shared exceeds its 2.5% threshold OR LR exceeds its 2.5% threshold",
            "score_scale": max(float(bonf_cal_score.std()), 1e-8),
        }
        bonf_metrics = detection_metrics(bonf_clean_score, bonf_adv_score,
                                        fused_predictions,
                                        torch.cat([batch["logits"].argmax(1) for batch in batches]).numpy(),
                                        labels.numpy(), bonf_calibration)
        reports["shared_plus_lr_bonferroni"] = {
            "scope": "transfer-only; Bonferroni-style component thresholds calibrated at 2.5% each",
            "calibration": bonf_calibration,
            "metrics": bonf_metrics,
            "accepted_adaptive_witnesses": int((bonf_adv_score <= 0).sum()),
        }
        import matplotlib.pyplot as plt

        accepted_joint = bonf_adv_score <= 0
        figure, axis = plt.subplots(figsize=(8.4, 6.2), constrained_layout=True)
        axis.scatter(shared_clean, lr_clean, s=26, alpha=0.5, color="#65758b",
                     edgecolors="none", label="Clean paired inputs")
        axis.scatter(shared_adv[accepted_joint], lr_adv[accepted_joint], s=38,
                     alpha=0.82, color="#17805d", edgecolors="white", linewidths=0.4,
                     label=f"Jointly accepted witnesses ({int(accepted_joint.sum())}/64)")
        axis.scatter(shared_adv[~accepted_joint], lr_adv[~accepted_joint], s=38,
                     alpha=0.82, color="#c34d4d", edgecolors="white", linewidths=0.4,
                     label=f"Rejected by at least one detector ({int((~accepted_joint).sum())}/64)")
        axis.axvline(float(shared_bonf["threshold"]), color="#17805d", linestyle="--", linewidth=1.4)
        axis.axhline(float(lr_bonf["threshold"]), color="#17805d", linestyle="--", linewidth=1.4)
        axis.set_xlabel("Shared-reference score")
        axis.set_ylabel("LR residual score")
        axis.set_title("CIFAR-100 / ResNet50: adaptive witness transfer")
        axis.text(0.02, 0.98, "Dashed lines: per-score 2.5% calibration thresholds",
                  transform=axis.transAxes, va="top", ha="left", fontsize=9)
        axis.legend(frameon=False, loc="lower right")
        axis.grid(alpha=0.16)
        figure.savefig(directory / "witness_overlap.png", dpi=180)
        asset_dir = ROOT / "docs/studies/mechanisms/assets"
        asset_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(asset_dir / "adaptive_cifar100_transfer_scatter.png", dpi=180)
        plt.close(figure)
        result = {
            "scope": "exploratory detector-transfer audit on 64 clean-correct CIFAR-100/ResNet50 development witnesses",
            "source_adaptive_run": str(source_run),
            "source_shared_result": source_metrics["metrics"],
            "threshold_source": "same frozen 1,000-image dev_threshold split; target FPR 5% separately per score",
            "official_test_used": False,
            "transfer_results": reports,
        }
        save_json(directory / "transfer_metrics.json", result)
        finish_run(directory, "complete")
        print("TRANSFER AUDIT " + json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(directory, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
