"""Complete a frozen MSTAR shared-reference run with full-test AutoAttack."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import TensorDataset

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/studies/sar_layer_fusion")]

from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference import SharedReferenceDetector
from scripts.studies.mechanisms.run_mstar_shared_reference import (
    load_model, make_data, make_loader, score,
)


def paired_metrics(clean_logits, clean_scores, labels, adv_logits, adv_scores, threshold):
    clean_pred, adv_pred = clean_logits.argmax(1), adv_logits.argmax(1)
    correct = clean_pred.eq(labels)
    successful = correct & adv_pred.ne(labels)
    detected = adv_scores > threshold
    selected_clean, selected_adv = clean_scores[correct], adv_scores[successful]
    target = np.r_[np.zeros(len(selected_clean)), np.ones(len(selected_adv))]
    values = np.r_[selected_clean.numpy(), selected_adv.numpy()]
    return {
        "num_samples": int(len(labels)), "clean_correct": int(correct.sum()),
        "successful_attacks": int(successful.sum()),
        "attack_success_rate_on_clean_correct": float(successful.sum() / max(int(correct.sum()), 1)),
        "clean_fpr_all": float((clean_scores > threshold).float().mean()),
        "clean_fpr_clean_correct": float((clean_scores[correct] > threshold).float().mean()) if correct.any() else None,
        "successful_attack_detection_rate": float(detected[successful].float().mean()) if successful.any() else None,
        "successful_attack_bypass_rate": float((~detected[successful]).float().mean()) if successful.any() else None,
        "paper_protocol_auroc": float(roc_auc_score(target, values)) if len(selected_adv) else None,
        "paper_protocol_aupr": float(average_precision_score(target, values)) if len(selected_adv) else None,
    }


def per_class(labels, clean_logits, clean_scores, adv_logits, adv_scores, threshold):
    clean_pred, adv_pred = clean_logits.argmax(1), adv_logits.argmax(1)
    result = {}
    for class_id in range(clean_logits.shape[1]):
        group = labels.eq(class_id)
        correct = group & clean_pred.eq(labels)
        success = correct & adv_pred.ne(labels)
        result[str(class_id)] = {
            "clean_count": int(group.sum()), "clean_correct": int(correct.sum()),
            "clean_fpr": float((clean_scores[group] > threshold).float().mean()) if group.any() else None,
            "successful_attacks": int(success.sum()),
            "successful_attack_detection_rate": float((adv_scores[success] > threshold).float().mean()) if success.any() else None,
            "successful_attack_bypass_rate": float((adv_scores[success] <= threshold).float().mean()) if success.any() else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/mstar_resnet18_shared_reference_autoattack_completion.yaml")
    parser.add_argument("--run-dir", help="Resume a prior completion run")
    args = parser.parse_args()
    cfg = load_config(args.config)
    study = cfg["autoattack_completion"]
    source_run = resolve_path(study["source_run"])
    output = resolve_path(args.run_dir) if args.run_dir else create_run(cfg, "mechanisms-mstar-shared-autoattack-completion")
    if not output.is_dir():
        raise FileNotFoundError(output)
    print(f"RUN_DIRECTORY={output}", flush=True)
    started = time.perf_counter()
    try:
        seed_everything(int(cfg["seed"]))
        torch.set_num_threads(int(cfg["cpu_threads"]))
        device = choose_device(cfg["device"])
        data, manifest = make_data(cfg)
        frozen_manifest = json.loads((source_run / "splits.json").read_text(encoding="utf-8"))
        if manifest["calibration_indices_in_validation"] != frozen_manifest["calibration_indices_in_validation"]:
            raise ValueError("Reconstructed calibration IDs differ from the completed shared run")
        model, model_meta = load_model(cfg, device)
        prior_model = json.loads((source_run / "classifier.json").read_text(encoding="utf-8"))
        if model_meta["sha256"] != prior_model["sha256"]:
            raise ValueError("Classifier checkpoint hash differs from the frozen shared run")
        detector = SharedReferenceDetector(model, cfg["shared"], device)
        payload = torch.load(source_run / "shared_detector.pt", map_location="cpu", weights_only=True)
        if payload["classifier_sha256"] != model_meta["sha256"]:
            raise ValueError("Shared detector checkpoint is bound to another classifier")
        detector.restore(payload["state"])
        detector.cfg["solver_steps"] = int(cfg["shared"]["final_solver_steps"])
        threshold_info = json.loads((source_run / "threshold.json").read_text(encoding="utf-8"))
        threshold = float(threshold_info["threshold"])
        clean = torch.load(source_run / "test_clean_scores.pt", map_location="cpu", weights_only=True)
        if len(clean["ids"]) != len(data["test"]) or clean["ids"].tolist() != list(range(len(data["test"]))):
            raise ValueError("Frozen clean scores do not cover test IDs in canonical order")

        cache_root = resolve_path(study["source_cache_run"])
        cache_path = cache_root / study["source_attack"]
        cache_metrics_path = cache_root / study["source_metrics"]
        target_cal_path = cache_root / study["source_target_calibration"]
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        cache_metrics = json.loads(cache_metrics_path.read_text(encoding="utf-8"))
        target_cal = json.loads(target_cal_path.read_text(encoding="utf-8"))
        expected_ids = [int(x) for x in target_cal["evaluation_ids"]]
        expected_digest = stable_hash(expected_ids)
        if expected_digest != cache_metrics["evaluation_ids_sha256"]:
            raise ValueError("Cached AutoAttack evaluation-ID digest differs from its source manifest")
        if cache_metrics["model"]["checkpoint_sha256"] != model_meta["sha256"]:
            raise ValueError("Cached AutoAttack was generated with a different classifier checkpoint")
        if abs(float(cache_metrics["epsilon_linf"]) - float(cfg["attack"]["epsilon"])) > 1e-12:
            raise ValueError("Cached AutoAttack epsilon differs from the frozen experiment budget")
        cache_ids = [int(x) for x in cache["ids"].tolist()]
        if cache_ids != expected_ids or len(set(cache_ids)) != len(cache_ids):
            raise ValueError("Cached AutoAttack rows do not match the frozen source evaluation IDs")

        images_by_id, labels_by_id = {}, {}
        for idx in range(len(data["test"])):
            x, y, _ = data["test"][idx]
            images_by_id[idx], labels_by_id[idx] = x, int(y)
        cached_originals = cache["originals"].float()
        cached_adv = cache["adversarial"].float()
        cached_labels = cache["labels"].long()
        torch.testing.assert_close(cached_labels, torch.tensor([labels_by_id[i] for i in cache_ids]))
        indexed_originals = torch.stack([images_by_id[i] for i in cache_ids])
        torch.testing.assert_close(cached_originals, indexed_originals, atol=0, rtol=0)
        cached_linf = (cached_adv - cached_originals).flatten(1).abs().amax(1)
        if cached_linf.max() > float(cfg["attack"]["epsilon"]) + 1e-6 or cached_adv.min() < 0 or cached_adv.max() > 1:
            raise ValueError("Cached AutoAttack violates the frozen pixel/Linf constraint")

        adv_by_id = {sample_id: cached_adv[row] for row, sample_id in enumerate(cache_ids)}
        missing = sorted(set(range(len(data["test"]))) - set(cache_ids))
        if set(missing) != set(int(x) for x in target_cal["calibration_ids"]):
            raise ValueError("The cached and missing IDs do not form the expected complete test partition")
        batch_size = int(study["batch_size"])
        batch_dir = output / "missing_attack_batches"
        batch_dir.mkdir(exist_ok=True)
        import torchattacks
        attacker = torchattacks.AutoAttack(model, norm="Linf", eps=float(cfg["attack"]["epsilon"]),
                                           version="standard", n_classes=10, verbose=False)
        for start in range(0, len(missing), batch_size):
            ids = missing[start:start + batch_size]
            batch_path = batch_dir / f"batch_{start:04d}.pt"
            if batch_path.is_file():
                batch = torch.load(batch_path, map_location="cpu", weights_only=True)
                if batch["ids"].tolist() != ids:
                    raise ValueError("Resume AutoAttack batch IDs mismatch")
                candidates = batch["adversarial"]
            else:
                originals = torch.stack([images_by_id[i] for i in ids]).to(device)
                labels = torch.tensor([labels_by_id[i] for i in ids], device=device)
                with torch.enable_grad():
                    candidates = attacker(originals, labels).detach()
                norms = (candidates - originals).flatten(1).abs().amax(1)
                if norms.max() > float(cfg["attack"]["epsilon"]) + 1e-6 or candidates.min() < 0 or candidates.max() > 1:
                    raise ValueError("Generated AutoAttack batch violates pixel/Linf constraints")
                torch.save({"ids": torch.tensor(ids), "originals": originals.cpu(),
                            "labels": labels.cpu(), "adversarial": candidates.cpu()}, batch_path)
                candidates = candidates.cpu()
            for row, sample_id in enumerate(ids):
                adv_by_id[sample_id] = candidates[row].float()
            print(f"AutoAttack missing IDs: {min(start + batch_size, len(missing))}/{len(missing)}", flush=True)

        ordered_ids = list(range(len(data["test"])))
        adversarial = torch.stack([adv_by_id[i] for i in ordered_ids])
        labels = clean["labels"].long()
        attack_data = TensorDataset(adversarial, labels, torch.tensor(ordered_ids))
        adv_scores, adv_logits = [], []
        with torch.inference_mode():
            for start in range(0, len(adversarial), int(cfg["score_batch_size"])):
                stop = min(start + int(cfg["score_batch_size"]), len(adversarial))
                logits, values, gaps = score(detector, adversarial[start:stop].to(device), int(cfg["shared"]["final_solver_steps"]))
                adv_logits.append(logits.cpu()); adv_scores.append(values.cpu())
                if start == 0 or stop == len(adversarial) or stop % 256 < int(cfg["score_batch_size"]):
                    print(f"Rescore full AutoAttack: {stop}/{len(adversarial)}", flush=True)
        adv_logits, adv_scores = torch.cat(adv_logits), torch.cat(adv_scores)
        linf = (adversarial - torch.stack([images_by_id[i] for i in ordered_ids])).flatten(1).abs().amax(1)
        result = paired_metrics(clean["logits"], clean["scores"], labels,
                                adv_logits, adv_scores, threshold)
        result["max_linf"] = float(linf.max())
        result["per_class"] = per_class(labels, clean["logits"], clean["scores"], adv_logits,
                                         adv_scores, threshold)
        result["threshold_source"] = {"threshold": threshold, "calibration_size": threshold_info["calibration_size"],
                                      "target_fpr": threshold_info["target_fpr"],
                                      "calibration_empirical_fpr": threshold_info["empirical_calibration_fpr"]}
        full_path = output / "test_autoattack_full.pt"
        torch.save({"ids": torch.tensor(ordered_ids), "labels": labels,
                    "originals": torch.stack([images_by_id[i] for i in ordered_ids]),
                    "adversarial": adversarial, "clean_logits": clean["logits"],
                    "clean_scores": clean["scores"], "adversarial_logits": adv_logits,
                    "adversarial_scores": adv_scores, "linf": linf, "threshold": threshold,
                    "epsilon": cfg["attack"]["epsilon"]}, full_path)
        summary = {"scope": "full 2,425-image exploratory MSTAR/ResNet18 AutoAttack evaluation at frozen shared-reference threshold",
                   "source_shared_run": str(source_run), "source_shared_metrics": json.loads((source_run / "mechanism_metrics.json").read_text(encoding="utf-8")),
                   "autoattack": result,
                   "cache_reuse": {"source": str(cache_path), "reused_count": len(cache_ids),
                                   "newly_attacked_count": len(missing), "full_count": len(ordered_ids),
                                   "source_model_sha256": cache_metrics["model"]["checkpoint_sha256"],
                                   "current_model_sha256": model_meta["sha256"],
                                   "source_evaluation_ids_sha256": cache_metrics["evaluation_ids_sha256"],
                                   "source_cache_revalidated": True},
                   "elapsed_seconds": time.perf_counter() - started,
                   "official_test_used": True,
                   "interpretation": "The official MSTAR 15-degree test split has already been inspected in earlier detector research; this is a full-set exploratory comparison, not a blind final evaluation."}
        save_json(output / "autoattack_completion.json", summary)
        save_json(source_run / "autoattack_completion_reference.json", {"completion_run": str(output),
                  "metrics_path": str(output / "autoattack_completion.json"), "autoattack": result})
        finish_run(output, "complete")
        print("MSTAR FULL AUTOATTACK COMPLETION " + json.dumps({k: v for k, v in summary.items() if k != "source_shared_metrics"}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(output, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
