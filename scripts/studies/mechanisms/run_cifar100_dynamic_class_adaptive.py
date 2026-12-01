"""Refine CIFAR-100 PGD starts against the actual predicted-class LR score.

The detector score is recomputed for argmax(logits) at every iteration. The
QP solution is detached and the score is differentiated by Danskin's theorem,
avoiding backpropagation through thousands of FISTA iterations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import IndexedSubset, make_loader, stratified_partition
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.mechanisms.common import margin
from research.r002_shared_reference import SharedReferenceDetector
from research.r002_shared_reference.qp import solve_simplex_qp
from scripts.studies.mechanisms.run_mechanisms import binding_for, context, make_detectors


def exact_score_and_gradient(detector, images, qp_steps):
    """Evaluate score at current argmax and its envelope gradient."""
    if torch.is_grad_enabled() and images.requires_grad:
        # A prior no-grad scoring pass may have cached tensors created in
        # inference_mode; rebuild those constant Gram banks for autograd use.
        detector._grams.clear()
    logits, features = detector.features(images)
    classes = logits.argmax(1).detach()
    gram, linear, constant = detector.objective(features, classes, return_terms=True)
    with torch.no_grad():
        weights, value, gap = solve_simplex_qp(gram.detach(), linear.detach(), constant.detach(), qp_steps)
    score = (weights * (torch.bmm(gram, weights.unsqueeze(-1)).squeeze(-1) - 2 * linear)).sum(1) + constant
    return logits, score, gap, classes


def select_clean_correct(data, model, device, limit, seed, batch_size):
    rows = []
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            batch = data.indices[start:start + batch_size]
            images = torch.stack([data.source[i][0] for i in batch]).to(device)
            labels = torch.tensor([int(data.source.targets[i]) for i in batch], device=device)
            correct = model(images).argmax(1).eq(labels).cpu().numpy()
            rows.extend((sample_id, int(data.source.targets[sample_id]))
                        for sample_id, keep in zip(batch, correct) if keep)
    if limit <= 0 or limit >= len(rows):
        return [row[0] for row in rows]
    labels = [row[1] for row in rows]
    positions, _ = stratified_partition(labels, limit, seed)
    return [rows[i][0] for i in positions]


def attack_batch(detector, original, labels, warm, tau, score_scale, cfg, qp_steps, seed):
    eps, alpha = float(cfg["epsilon"]), float(cfg["step_size"])
    detector.model.eval().requires_grad_(False)
    generator = torch.Generator(device=original.device).manual_seed(seed)
    nclasses = detector.model(original).shape[1]
    with torch.inference_mode():
        warm_logits = detector.model(warm)
    if not warm_logits.argmax(1).ne(labels).all():
        raise ValueError("Warm-start batch must already be misclassified")
    scale = max(float(score_scale), 1e-8)

    best_wrong = warm.detach().clone()
    best_wrong_logits = warm_logits.detach().clone()
    best_wrong_scores = torch.full((len(original),), torch.inf, device=original.device)
    best_accept = warm.detach().clone()
    best_accept_logits = warm_logits.detach().clone()
    best_accept_scores = torch.full((len(original),), torch.inf, device=original.device)
    steps_taken = torch.zeros(len(original), dtype=torch.long, device=original.device)
    traces = []

    def observe(candidate):
        nonlocal best_wrong, best_wrong_logits, best_wrong_scores
        nonlocal best_accept, best_accept_logits, best_accept_scores
        with torch.inference_mode():
            logits, score, _, _ = exact_score_and_gradient(detector, candidate, qp_steps)
            prediction = logits.argmax(1)
            wrong = prediction.ne(labels)
            norm = (candidate - original).flatten(1).abs().amax(1)
            valid = norm.le(eps + 1e-6) & candidate.flatten(1).amin(1).ge(0) & candidate.flatten(1).amax(1).le(1)
            better_wrong = wrong & valid & score.lt(best_wrong_scores)
            best_wrong[better_wrong] = candidate[better_wrong]
            best_wrong_logits[better_wrong] = logits[better_wrong]
            best_wrong_scores[better_wrong] = score[better_wrong]
            accepted = wrong & valid & score.le(tau) & torch.isfinite(score)
            better_accept = accepted & score.lt(best_accept_scores)
            best_accept[better_accept] = candidate[better_accept]
            best_accept_logits[better_accept] = logits[better_accept]
            best_accept_scores[better_accept] = score[better_accept]
            return accepted

    observe(warm)
    current = warm.detach().clone()
    previous_predictions = warm_logits.argmax(1)
    class_switches = torch.zeros(len(original), dtype=torch.long, device=original.device)
    for step in range(int(cfg["steps"]) + 1):
        accepted = observe(current)
        if step == int(cfg["steps"]):
            traces.append({"step": step, "accepted": int(accepted.sum()),
                           "class_switches": class_switches.tolist()})
            break
        with torch.enable_grad():
            x = current.detach().requires_grad_(True)
            logits, score, gap, predicted = exact_score_and_gradient(detector, x, qp_steps)
            wrong_margin = -margin(logits, labels)
            margin_scale = logits.detach().std(1, unbiased=False).clamp_min(1.0)
            preserve_error = F.relu(float(cfg["kappa"]) - wrong_margin) / margin_scale
            # Recompute argmax inside exact_score_and_gradient every iteration;
            # the detector gradient therefore follows the currently deployed
            # class-conditioned reference bank, not a stale target class.
            score_penalty = F.relu((score - tau) / scale + float(cfg["acceptance_slack"]))
            objective = preserve_error + float(cfg["lambda_score"]) * score_penalty
            gradient = torch.autograd.grad(objective.sum(), x)[0]
        if not torch.isfinite(gradient).all() or not torch.isfinite(score).all():
            raise FloatingPointError("Nonfinite dynamic-class adaptive gradient/score")
        class_switches += predicted.ne(previous_predictions).long()
        previous_predictions = predicted.detach()
        update = gradient.flatten(1).abs().amax(1).gt(0)
        steps_taken += update.long()
        step_size = alpha * (1.0 if step < int(cfg["steps"]) * 0.5 else 0.25)
        with torch.no_grad():
            current = x - step_size * gradient.sign()
            current = torch.maximum(torch.minimum(current, original + eps), original - eps).clamp(0, 1)
    # Accepted candidates dominate; otherwise retain the lowest-score true error.
    has_accept = torch.isfinite(best_accept_scores)
    result_images = torch.where(has_accept[:, None, None, None], best_accept, best_wrong)
    result_logits = torch.where(has_accept[:, None], best_accept_logits, best_wrong_logits)
    result_scores = torch.where(has_accept, best_accept_scores, best_wrong_scores)
    with torch.inference_mode():
        verified_logits, verified_scores, verified_gap, _ = exact_score_and_gradient(detector, result_images, qp_steps)
    return result_images.detach(), verified_logits.detach(), verified_scores.detach(), {
        "trace": traces, "accepted_count": int((verified_logits.argmax(1).ne(labels) & verified_scores.le(tau)).sum()),
        "misclassified_count": int(verified_logits.argmax(1).ne(labels).sum()),
        "warm_accepted_count": int((warm_logits.argmax(1).ne(labels) &
                                    exact_score_and_gradient(detector, warm, qp_steps)[1].le(tau)).sum()),
        "gradient_updates": int(steps_taken.sum()),
        "max_relative_fw_gap": float((verified_gap / (1 + verified_scores.abs())).max()),
        "predictions": verified_logits.argmax(1).tolist(),
        "scores": verified_scores.tolist(),
        "accepted": (verified_logits.argmax(1).ne(labels) & verified_scores.le(tau)).tolist(),
        "best_wrong_scores": best_wrong_scores.tolist(),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/cifar100_resnet50_adaptive_refinement.yaml")
    parser.add_argument("--limit", type=int, default=64, help="0 means all clean-correct development images")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--qp-steps", type=int)
    parser.add_argument("--run-dir", help="Resume/reuse an existing failed run directory")
    args = parser.parse_args()
    config = load_config(args.config)
    directory = resolve_path(args.run_dir) if args.run_dir else create_run(config, "mechanisms-cifar100-dynamic-adaptive")
    print(f"RUN_DIRECTORY={directory}", flush=True)
    try:
        seed_everything(int(config["seed"]))
        torch.set_num_threads(int(config.get("cpu_threads", 4)))
        device, data, model, binding = context(config, directory)
        study = config["adaptive_refinement"]
        detector = make_detectors(model, config, device)["shared"]
        payload = torch.load(resolve_path(study["detector_checkpoint"]), map_location="cpu", weights_only=True)
        if payload.get("format") != "advdetect_mechanism_v1" or payload.get("method") != "shared":
            raise ValueError("Unexpected shared-reference checkpoint")
        if payload["binding"] != binding_for("shared", config, binding):
            raise ValueError("Shared detector checkpoint binding mismatch")
        detector.restore(payload["state"])
        detector.model.eval().requires_grad_(False)
        qp_steps = int(args.qp_steps or study["qp_steps"])
        steps = int(args.steps or study["steps"])
        detector.cfg["solver_steps"] = qp_steps

        # Construct the same development calibration/evaluation identities as P1.
        source_run = resolve_path(study["source_run"])
        source_split = json.loads((source_run / "splits.json").read_text(encoding="utf-8"))
        calibration_data = data["dev_threshold"]
        eval_data = data["dev_evaluate"]
        warm_payload = torch.load(resolve_path(study["pgd_warm_start"]), map_location="cpu", weights_only=True)
        if warm_payload["ids"].tolist() != source_split["splits"]["dev_evaluate"]["indices"]:
            raise ValueError("PGD warm-start IDs differ from the frozen P1 evaluation split")
        warm_by_id = {int(i): warm_payload["images"][j] for j, i in enumerate(warm_payload["ids"].tolist())}

        def collect_scores(dataset, label):
            values, logits = [], []
            score_batch_size = int(study.get("score_batch_size", 16))
            started = time.perf_counter()
            with torch.inference_mode():
                for batch_no, (images, _, _) in enumerate(make_loader(dataset, {**config, "batch_size": score_batch_size})):
                    out, score, _, _ = exact_score_and_gradient(detector, images.to(device), qp_steps)
                    logits.append(out.cpu()); values.append(score.cpu())
                    if batch_no == 0 or (batch_no + 1) % 10 == 0 or (batch_no + 1) * score_batch_size >= len(dataset):
                        print(f"{label} scored={min((batch_no+1)*score_batch_size,len(dataset))}/{len(dataset)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
            return torch.cat(values), torch.cat(logits)

        cache_path = directory / "calibration_clean_scores.pt"
        if cache_path.is_file():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            cal_scores, cal_logits = cached["cal_scores"], cached["cal_logits"]
            clean_scores, clean_logits = cached["clean_scores"], cached["clean_logits"]
            print("resumed cached 2,000-step calibration/clean scores", flush=True)
        else:
            cal_scores, cal_logits = collect_scores(calibration_data, "calibration")
            clean_scores, clean_logits = collect_scores(eval_data, "clean-evaluation")
            torch.save({"cal_scores": cal_scores, "cal_logits": cal_logits,
                        "clean_scores": clean_scores, "clean_logits": clean_logits}, cache_path)
        calibration = calibrate_threshold(cal_scores.numpy(), 0.05)
        all_ids = select_clean_correct(eval_data, model, device, args.limit, int(study["seed"]), 4)
        sample_manifest = {"all_clean_correct_development_ids": select_clean_correct(eval_data, model, device, 0, int(study["seed"]), 4),
                          "selected_ids": all_ids}
        save_json(directory / "sample_selection.json", sample_manifest)
        lookup = {int(sample_id): position for position, sample_id in enumerate(eval_data.indices)}
        selected = IndexedSubset(eval_data.source, all_ids, "adaptive_dynamic_subset")
        cfg = dict(study)
        cfg["steps"] = steps
        batch_size = int(study["batch_size"])
        batches = []
        started = time.perf_counter()
        for start in range(0, len(selected), batch_size):
            local = selected.indices[start:start + batch_size]
            images = torch.stack([selected.source[i][0] for i in local])
            labels = torch.tensor([int(selected.source.targets[i]) for i in local], dtype=torch.long, device=device)
            warm = torch.stack([warm_by_id[i] for i in local]).to(device)
            attack_images, logits, scores, trace = attack_batch(
                detector, images.to(device), labels, warm, float(calibration["threshold"]),
                float(calibration["score_scale"]), cfg, qp_steps, int(study["seed"]) + start * 997)
            batch = {"ids": torch.tensor(local), "labels": labels.cpu(), "originals": images,
                     "warm": warm.cpu(), "adversarial": attack_images.cpu(), "logits": logits.cpu(),
                     "scores": scores.cpu(), "trace": trace}
            batch_path = directory / f"batch_{start:05d}.pt"
            torch.save(batch, batch_path)
            batches.append(batch)
            print(f"adaptive rows={min(start+len(local),len(selected))}/{len(selected)} accepted={trace['accepted_count']}/{len(local)} warm_accepted={trace['warm_accepted_count']} steps={steps} qp={qp_steps} elapsed={time.perf_counter()-started:.1f}s", flush=True)

        attacked_scores = torch.cat([x["scores"] for x in batches])
        attacked_logits = torch.cat([x["logits"] for x in batches])
        attacked_labels = torch.cat([x["labels"] for x in batches])
        attacked_ids = torch.cat([x["ids"] for x in batches]).tolist()
        positions = torch.tensor([lookup[i] for i in attacked_ids], dtype=torch.long)
        metrics = detection_metrics(clean_scores[positions].numpy(), attacked_scores.numpy(),
                                    clean_logits[positions].argmax(1).numpy(), attacked_logits.argmax(1).numpy(),
                                    attacked_labels.numpy(), calibration)
        result = {
            "scope": "exploratory dynamic-argmax white-box joint attack on a stratified clean-correct development subset",
            "method": "PGD warm start + per-iteration actual-argmax detector score + Danskin/envelope gradient + misclassification-margin constraint",
            "sample_count": len(selected), "all_clean_correct_count": len(sample_manifest["all_clean_correct_development_ids"]),
            "sample_ids_sha256": hashlib.sha256(np.asarray(attacked_ids, dtype="<i8").tobytes()).hexdigest(),
            "calibration": calibration, "protocol": cfg, "qp_steps": qp_steps,
            "metrics": metrics, "elapsed_seconds": time.perf_counter() - started,
            "batch_traces": [x["trace"] for x in batches],
            "threshold_source": "same held-out dev_threshold split, rescored at configured QP steps",
            "official_test_used": False,
        }
        save_json(directory / "adaptive_metrics.json", result)
        finish_run(directory, "complete")
        print("DYNAMIC ADAPTIVE RESULT " + json.dumps({k: v for k, v in result.items() if k != "batch_traces"}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(directory, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
