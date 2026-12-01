"""Fit/test normal class-support scores and attack each detector on CIFAR-100."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json, seed_everything
from advdetect.utils.config import load_config, resolve_path
from research.r014_reference_support.detector import ReferenceSupport
from scripts.studies.mechanisms.run_mechanisms import context


MODES = ("early_gap", "full_gap", "full_distance")


@torch.inference_mode()
def collect(detector, dataset, device, batch_size, names=MODES, label="score"):
    scores, predictions, labels, ids = {name: [] for name in names}, [], [], []
    started = time.perf_counter()
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = torch.stack([row[0] for row in rows]).to(device)
        y = torch.as_tensor([int(row[1]) for row in rows], device=device)
        logits, values, _ = detector.evaluate(images, names)
        predictions.append(logits.argmax(1).cpu())
        for name in names:
            scores[name].append(values[name].float().cpu())
        labels.append(y.cpu()); ids.extend(int(row[2]) for row in rows)
        if start == 0 or (start + batch_size) % 200 < batch_size or start + batch_size >= len(dataset):
            print(f"{label} scored={min(start + batch_size, len(dataset))}/{len(dataset)} "
                  f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
    return {"scores": {k: torch.cat(v) for k, v in scores.items()},
            "predictions": torch.cat(predictions), "labels": torch.cat(labels),
            "ids": torch.tensor(ids)}


def support_attack(detector, mode, original, labels, warm, calibration, cfg, seed):
    epsilon, alpha = float(cfg["epsilon"]), float(cfg["step_size"])
    tau = float(calibration["threshold"])
    scale = max(float(calibration["score_scale"]), 1e-8)
    detector.model.eval().requires_grad_(False)
    current = warm.detach().clone()
    with torch.inference_mode():
        logits = detector.model(current)
    if not logits.argmax(1).ne(labels).all():
        raise ValueError("PGD warm start must misclassify every selected input")
    best_wrong = current.clone()
    best_wrong_score = torch.full((len(original),), torch.inf, device=original.device)
    best_accept = current.clone()
    best_accept_score = torch.full_like(best_wrong_score, torch.inf)
    generator = torch.Generator(device=original.device).manual_seed(seed)
    traces = []
    previous_prediction = logits.argmax(1)
    class_switches = torch.zeros(len(original), dtype=torch.long, device=original.device)

    @torch.no_grad()
    def observe(x):
        logits_now, values, _ = detector.evaluate(x, [mode])
        score = values[mode]
        prediction = logits_now.argmax(1)
        norm = (x - original).flatten(1).abs().amax(1)
        valid = norm.le(epsilon + 1e-6) & x.flatten(1).amin(1).ge(0) & x.flatten(1).amax(1).le(1)
        wrong = prediction.ne(labels) & valid & torch.isfinite(score)
        update_wrong = wrong & score.lt(best_wrong_score)
        best_wrong[update_wrong] = x[update_wrong]
        best_wrong_score[update_wrong] = score[update_wrong]
        accepted = wrong & score.le(tau)
        update_accept = accepted & score.lt(best_accept_score)
        best_accept[update_accept] = x[update_accept]
        best_accept_score[update_accept] = score[update_accept]
        return logits_now, score, prediction, accepted

    # Dynamic-argmax joint objective; retain every real success across weights/restarts.
    for restart in range(int(cfg["restarts"])):
        for weight in cfg["lambdas"]:
            if torch.isfinite(best_accept_score).all():
                break
            if restart == 0 and weight == cfg["lambdas"][0]:
                current = warm.detach().clone()
            else:
                noise = (2 * torch.rand(original.shape, generator=generator,
                                        device=original.device) - 1) * epsilon
                current = (original + noise).clamp(0, 1)
            for step in range(int(cfg["steps"]) + 1):
                logits_now, score, prediction, accepted = observe(current)
                class_switches += prediction.ne(previous_prediction).long()
                previous_prediction = prediction.detach()
                if torch.isfinite(best_accept_score).all():
                    traces.append({"restart": restart, "lambda": float(weight), "step": step,
                                   "accepted": int(accepted.sum()), "cumulative_accepted": len(original),
                                   "early_stop": "all inputs have budget-verified misclassified accepted witnesses"})
                    break
                if step == int(cfg["steps"]):
                    traces.append({"restart": restart, "lambda": float(weight), "step": step,
                                   "accepted": int(accepted.sum()),
                                   "cumulative_accepted": int(torch.isfinite(best_accept_score).sum())})
                    break
                with torch.enable_grad():
                    x = current.detach().requires_grad_(True)
                    logits, values, _ = detector.evaluate(x, [mode])
                    selected_logits = logits.gather(1, labels[:, None]).squeeze(1)
                    competing_logits = logits.masked_fill(
                        F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1)
                    error_margin = competing_logits - selected_logits
                    class_scale = logits.detach().std(1, unbiased=False).clamp_min(1.0)
                    classification = F.relu(float(cfg["kappa"]) - error_margin) / class_scale
                    score_penalty = F.relu((values[mode] - tau) / scale +
                                           float(cfg.get("acceptance_slack", 0.1)))
                    objective = classification + float(weight) * score_penalty
                    gradient = torch.autograd.grad(objective.sum(), x)[0]
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError(f"Nonfinite {mode} adaptive gradient")
                step_size = alpha if step < int(cfg["steps"]) // 2 else alpha * 0.25
                with torch.no_grad():
                    current = x - step_size * gradient.sign()
                    current = torch.maximum(torch.minimum(current, original + epsilon),
                                             original - epsilon).clamp(0, 1)
            print(f"{mode} restart={restart} lambda={weight} "
                  f"accepted={int(torch.isfinite(best_accept_score).sum())}/{len(original)}",
                  flush=True)

    has_accept = torch.isfinite(best_accept_score)
    adversarial = torch.where(has_accept[:, None, None, None], best_accept, best_wrong)
    with torch.inference_mode():
        final_logits, final_values, _ = detector.evaluate(adversarial, [mode])
        score = final_values[mode]
        pred = final_logits.argmax(1)
        linf = (adversarial - original).flatten(1).abs().amax(1)
        valid = (linf <= epsilon + 1e-6) & adversarial.flatten(1).amin(1).ge(0) & adversarial.flatten(1).amax(1).le(1)
        success = pred.ne(labels) & valid
        accepted = success & score.le(tau)
    return adversarial.detach(), final_logits.detach(), score.detach(), {
        "success": success.cpu().tolist(), "accepted": accepted.cpu().tolist(),
        "linf": linf.cpu().tolist(), "class_switches": class_switches.cpu().tolist(),
        "best_wrong_score": best_wrong_score.cpu().tolist(), "traces": traces,
        "accepted_count": int(accepted.sum()), "misclassified_count": int(success.sum()),
        "max_linf": float(linf.max()),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/cifar100_reference_support.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    study = config["reference_support"]
    directory = create_run(config, "mechanisms-cifar100-reference-support")
    print(f"RUN_DIRECTORY={directory}", flush=True)
    try:
        seed_everything(int(study["seed"]))
        torch.set_num_threads(int(config.get("cpu_threads", 4)))
        device, data, model, binding = context(config, directory)
        detector = ReferenceSupport(model, float(study["shrinkage"]))
        train_values = {"early": [], "full": []}; train_labels = []
        with torch.inference_mode():
            batch_size = int(study["batch_size"])
            for start in range(0, len(data["reference"]), batch_size):
                rows = [data["reference"][i] for i in range(start, min(start + batch_size, len(data["reference"])))]
                images = torch.stack([row[0] for row in rows]).to(device)
                _, features = detector.features(images)
                for key in train_values:
                    train_values[key].append(features[key].cpu())
                train_labels.extend(int(row[1]) for row in rows)
                if start == 0 or start + batch_size >= len(data["reference"]) or (start + batch_size) % 512 < batch_size:
                    print(f"reference features={min(start + batch_size, len(data['reference']))}/{len(data['reference'])}", flush=True)
        detector.fit_features({k: torch.cat(v) for k, v in train_values.items()},
                              torch.tensor(train_labels), int(config["model"]["num_classes"]))
        torch.save({"states": detector.states, "shrinkage": detector.shrinkage}, directory / "reference_support.pt")

        calibration_data = data["dev_threshold"]
        calibration = collect(detector, calibration_data, device, int(study["batch_size"]), label="threshold")
        thresholds = {name: calibrate_threshold(calibration["scores"][name].numpy(),
                      float(study["target_fpr"])) for name in MODES}
        all_clean = collect(detector, data["dev_evaluate"], device,
                            int(study["batch_size"]), label="all-clean-evaluation")
        clean_summary = {name: {"num_normal": len(all_clean["labels"]),
                              "clean_fpr_all_1000": float((all_clean["scores"][name] > float(thresholds[name]["threshold"])).float().mean())}
                         for name in MODES}
        source_run = resolve_path(study["source_run"])
        source_metrics = json.loads((source_run / "adaptive_metrics.json").read_text(encoding="utf-8"))
        sample_ids = json.loads((source_run / "sample_selection.json").read_text(encoding="utf-8"))["selected_ids"]
        batches = [torch.load(path, map_location="cpu", weights_only=True)
                   for path in sorted(source_run.glob("batch_*.pt"))]
        originals = torch.cat([b["originals"] for b in batches])
        warm = torch.cat([b["warm"] for b in batches]).to(device)
        labels = torch.cat([b["labels"] for b in batches]).to(device)
        saved_ids = torch.cat([b["ids"] for b in batches]).tolist()
        if saved_ids != sample_ids or len(saved_ids) != len(set(saved_ids)):
            raise ValueError("Source adaptive image IDs differ from their saved witness batches")
        dataset = torch.utils.data.TensorDataset(originals, labels.cpu(), torch.tensor(saved_ids))
        clean = collect(detector, dataset, device, int(study["batch_size"]), label="paired-clean")

        # Transfer source-optimized points and attack every score on the same 64 inputs.
        source_adv = torch.cat([b["adversarial"] for b in batches]).to(device)
        transfer = {}
        for mode in MODES:
            with torch.inference_mode():
                source_logits, source_scores, _ = detector.evaluate(source_adv, [mode])
            tau = float(thresholds[mode]["threshold"])
            transfer[mode] = {
                "accepted_existing_shared_witnesses": int((source_logits.argmax(1).ne(labels) & source_scores[mode].le(tau)).sum()),
                "count": len(sample_ids),
            }

        joint_cfg = dict(study["joint_attack"])
        own_results = {}
        for mode in MODES:
            mode_dir = directory / mode
            mode_dir.mkdir(exist_ok=True)
            mode_scores, mode_logits, mode_labels, mode_ids, traces = [], [], [], [], []
            clean_positions = {int(value): index for index, value in enumerate(clean["ids"].tolist())}
            for start in range(0, len(sample_ids), int(study["attack_batch_size"])):
                stop = min(start + int(study["attack_batch_size"]), len(sample_ids))
                x = originals[start:stop].to(device)
                y = labels[start:stop]
                adv, logits, scores, trace = support_attack(
                    detector, mode, x, y, warm[start:stop], thresholds[mode], joint_cfg,
                    int(joint_cfg["seed"]) + start * 997)
                row = {"ids": torch.tensor(saved_ids[start:stop]), "labels": y.cpu(),
                       "originals": x.cpu(), "warm": warm[start:stop].cpu(),
                       "adversarial": adv.cpu(), "logits": logits.cpu(),
                       "scores": scores.cpu(), "trace": trace}
                path = mode_dir / f"batch_{start:05d}.pt"
                torch.save(row, path)
                mode_scores.append(scores.cpu()); mode_logits.append(logits.cpu())
                mode_labels.append(y.cpu()); mode_ids.extend(saved_ids[start:stop]); traces.append(trace)
            adv_score = torch.cat(mode_scores).numpy()
            adv_logits = torch.cat(mode_logits).argmax(1).numpy()
            positions = torch.tensor([clean_positions[int(sample_id)] for sample_id in mode_ids])
            clean_score = clean["scores"][mode][positions].numpy()
            clean_pred = clean["predictions"][positions].numpy()
            clean_labels = clean["labels"][positions].numpy()
            metrics = detection_metrics(clean_score, adv_score, clean_pred, adv_logits,
                                        clean_labels, thresholds[mode])
            own_results[mode] = {"metrics": metrics, "threshold": thresholds[mode],
                                 "batch_traces": traces, "transfer": transfer[mode]}
            print(f"{mode} joint={metrics['joint_success_rate_on_clean_correct']:.4f} "
                  f"attack_success={metrics['attack_success_rate_on_clean_correct']:.4f}", flush=True)

        result = {
            "scope": "exploratory CIFAR-100/ResNet50 development comparison on the same 64 clean-correct IDs",
            "method": "complete-GAP normal class support with separate early and mid/deep feature geometry",
            "fit_source": "6,400 normal reference images from the frozen held-out selection split; no adversarial fit images",
            "threshold_source": "same 1,000-image held-out dev_threshold split, separately calibrated at target FPR 5%",
            "source_shared_adaptive_metrics": source_metrics["metrics"],
            "calibration": thresholds,
            "all_normal_evaluation": clean_summary,
            "transfer_from_shared_attack": transfer,
            "adaptive_attack": own_results,
            "sample_count": len(sample_ids), "sample_ids": sample_ids,
            "official_test_used": False,
            "notes": ["The source attack is targeted at shared-reference; transfer is not adaptive robustness.",
                      "Each support detector is attacked using its own score, dynamic predicted class, and frozen threshold.",
                      "These are normal-data-fitted exploratory mechanisms, not certified robust detectors."],
        }
        save_json(directory / "reference_support_metrics.json", result)
        finish_run(directory, "complete")
        print("REFERENCE SUPPORT RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(directory, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
