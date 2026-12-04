"""Development-set standard and adaptive attacks for the probe-response pilot."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies" / "sar_layer_fusion"))
from advdetect.utils.artifacts import choose_device, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from run_probe_response import (
    MstarClassifier, ResponseRegressor, gaussian_blur, load_model, make_loaders,
    probe_images, response_rms, stage_forward,
)


def differentiable_score(model, regressor, payload, images, dataset_name, method_cfg):
    """Return logits and full-gradient-path anomaly scores for raw [0,1] images."""
    clean_logits, clean_features = stage_forward(model, images, dataset_name)
    condition = torch.cat([
        F.adaptive_avg_pool2d(clean_features[index], 1).flatten(1)
        for index in range(3)
    ], dim=1)
    bins = int(method_cfg["spatial_bins"])
    view_inputs, view_targets = [], []
    for spec in payload["probes"]:
        view, sigma = probe_images(images, spec)
        _, features = stage_forward(model, view, dataset_name)
        src = torch.cat([
            response_rms(clean_features[0] - features[0], bins),
            response_rms(clean_features[1] - features[1], bins),
        ], dim=1)
        tgt = torch.cat([
            response_rms(clean_features[2] - features[2], bins),
            response_rms(clean_features[3] - features[3], bins),
        ], dim=1)
        params = images.new_tensor([
            sigma / min(images.shape[-2:]), float(spec["blend"])
        ]).view(1, 2).expand(len(images), -1)
        view_inputs.append(torch.cat((condition, src, params), dim=1))
        view_targets.append(tgt)
    inputs = torch.stack(view_inputs, dim=1)
    targets = torch.stack(view_targets, dim=1)
    x_mean, x_std = payload["input_mean"].to(images.device), payload["input_std"].to(images.device)
    y_mean, y_std = payload["target_mean"].to(images.device), payload["target_std"].to(images.device)
    flat_x = ((inputs.reshape(-1, inputs.shape[-1]) - x_mean) / x_std)
    flat_y = ((targets.reshape(-1, targets.shape[-1]) - y_mean) / y_std)
    predictions = regressor(flat_x)
    if regressor.conditional_variance:
        mean, logvar = predictions.chunk(2, dim=-1)
        logvar = logvar.clamp(-6.0, 4.0)
        element = logvar + (mean - flat_y).square() * torch.exp(-logvar)
    else:
        element = (predictions - flat_y).square()
    element = element.reshape(len(images), inputs.shape[1], -1)
    component = torch.stack([element[..., :4].mean(-1), element[..., 4:].mean(-1)], dim=-1).flatten(1)
    if not regressor.conditional_variance:
        component = torch.log(component.clamp_min(1e-12))
    score_mean = torch.as_tensor(
        payload["score_scaling"].get("component_mean", payload["score_scaling"].get("log_error_mean")),
        device=images.device, dtype=images.dtype,
    )
    score_std = torch.as_tensor(
        payload["score_scaling"].get("component_std", payload["score_scaling"].get("log_error_std")),
        device=images.device, dtype=images.dtype,
    )
    scores = ((component - score_mean) / score_std).max(1).values
    return clean_logits, scores


def pgd_attack(model, regressor, payload, images, labels, dataset_name,
               method_cfg, eps, steps, step_size, adaptive_lambda=None, seed=0):
    generator = torch.Generator(device=images.device).manual_seed(seed)
    adv = images + torch.empty_like(images).uniform_(-eps, eps, generator=generator)
    adv = adv.clamp(0, 1).detach()
    best = adv.clone()
    best_rank = torch.full((len(images),), -float("inf"), device=images.device)
    for _ in range(steps):
        adv.requires_grad_(True)
        if adaptive_lambda is None:
            logits, _ = stage_forward(model, adv, dataset_name)
            scores = None
        else:
            logits, scores = differentiable_score(
                model, regressor, payload, adv, dataset_name, method_cfg
            )
        ce = F.cross_entropy(logits, labels, reduction="none")
        if adaptive_lambda is None:
            objective = ce
        else:
            # Untargeted misclassification plus explicit pressure to cross below
            # the calibrated detector threshold with a small acceptance margin.
            threshold = float(payload["threshold"])
            evasion = F.relu(scores - threshold + 0.15)
            objective = ce - adaptive_lambda * evasion
        grad = torch.autograd.grad(objective.sum(), adv, only_inputs=True)[0]
        with torch.no_grad():
            adv = adv + step_size * grad.sign()
            adv = torch.maximum(torch.minimum(adv, images + eps), images - eps).clamp(0, 1)
            candidate_logits, _ = stage_forward(model, adv, dataset_name)
            candidate_ce = F.cross_entropy(candidate_logits, labels, reduction="none")
            candidate_scores = None
            if adaptive_lambda is not None:
                _, candidate_scores = differentiable_score(
                    model, regressor, payload, adv, dataset_name, method_cfg
                )
            success = candidate_logits.argmax(1).ne(labels)
            if adaptive_lambda is None:
                rank = torch.where(success, 1e6 + candidate_ce, candidate_ce)
            else:
                rank = torch.where(
                    success, -candidate_scores,
                    candidate_ce - adaptive_lambda * torch.relu(candidate_scores - threshold),
                )
            improved = rank > best_rank
            best[improved] = adv[improved]
            best_rank[improved] = rank[improved]
        adv = adv.detach()
    return best.detach()


def metrics(clean_scores, adv_scores, clean_logits, adv_logits, labels, threshold):
    clean_pred = clean_logits.argmax(1)
    adv_pred = adv_logits.argmax(1)
    clean_correct = clean_pred.eq(labels)
    successful = clean_correct & adv_pred.ne(labels)
    detected = adv_scores.gt(threshold)
    labels_auc = torch.cat((torch.zeros_like(clean_scores), torch.ones_like(adv_scores))).cpu().numpy()
    scores_auc = torch.cat((clean_scores, adv_scores)).cpu().numpy()
    return {
        "n": int(labels.numel()), "clean_correct": int(clean_correct.sum()),
        "clean_fpr_all": float(clean_scores.gt(threshold).float().mean()),
        "attack_successes_from_clean_correct": int(successful.sum()),
        "attack_success_rate": float(successful.sum() / clean_correct.sum().clamp_min(1)),
        "clean_fpr_at_calibrated_threshold": float((clean_scores.gt(threshold) & clean_correct).sum() / clean_correct.sum().clamp_min(1)),
        "successful_attack_detection_rate": float((detected & successful).sum() / successful.sum().clamp_min(1)),
        "successful_attack_bypass_rate": float((~detected & successful).sum() / successful.sum().clamp_min(1)),
        "all_attack_detection_rate": float(detected.float().mean()),
        "clean_vs_attack_score_auroc": float(roc_auc_score(labels_auc, scores_auc)),
        "clean_score_mean": float(clean_scores.mean()), "attack_score_mean": float(adv_scores.mean()),
        "max_linf": 0.0,
    }


def evaluate(run_dir: Path, attack_name: str, limit: int, eps: float,
             steps: int, adaptive_lambdas: list[float], split: str = "selection",
             calibration_json: Path | None = None):
    config = load_config(run_dir / "config.yaml")
    dataset_name = config["dataset"]["name"]
    device = choose_device(config.get("device", "auto"))
    seed_everything(int(config["seed"]) + 91)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    model, classifier_meta = load_model(config, dataset_name, device)
    method_cfg = config["method"]
    artifact_path = run_dir / "probe_response_detector.pt"
    payload = torch.load(artifact_path, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    first_weight = state["network.0.weight"]
    regressor = ResponseRegressor(
        int(first_weight.shape[1]), [int(x) for x in payload["hidden_dims"]],
        int(payload["target_mean"].numel()), bool(payload.get("conditional_variance", False)),
    ).to(device)
    regressor.load_state_dict(state, strict=True)
    regressor.eval().requires_grad_(False)
    loaders, _, _ = make_loaders(config, dataset_name)
    source = loaders[split].dataset
    calibration_report = None
    selected_ids = None
    if calibration_json is not None:
        calibration_report = json.loads(calibration_json.read_text(encoding="utf-8"))
        selected_ids = [int(value) for value in calibration_report["evaluation_ids"]]
        if limit > 0:
            rng = np.random.default_rng(int(config["seed"]) + 2024)
            selected_ids = rng.choice(selected_ids, size=min(limit, len(selected_ids)), replace=False).tolist()
        subset = Subset(source, selected_ids)
    else:
        if limit <= 0:
            limit = len(source)
        if limit > len(source):
            raise ValueError(f"Requested {limit} samples from only {len(source)} images in {split}")
        subset = Subset(source, list(range(limit)))
    loader = DataLoader(subset, batch_size=min(16, int(config["batch_size"])), shuffle=False,
                        num_workers=int(config.get("num_workers", 0)))
    originals, labels, ids = [], [], []
    for batch_x, batch_y, batch_ids in loader:
        originals.append(batch_x); labels.append(batch_y); ids.append(batch_ids)
    originals = torch.cat(originals).to(device)
    labels = torch.cat(labels).to(device)
    ids = torch.cat(ids).long()
    n_samples = len(originals)
    if selected_ids is not None and ids.tolist() != selected_ids:
        raise ValueError("Loaded evaluation IDs differ from the frozen target-domain split")
    threshold = float(calibration_report["threshold"] if calibration_report else payload["threshold"])
    start = time.perf_counter()
    clean_logits_parts, clean_score_parts = [], []
    with torch.no_grad():
        for start_idx in range(0, n_samples, 16):
            x = originals[start_idx:start_idx + 16]
            logits, score = differentiable_score(model, regressor, payload, x, dataset_name, method_cfg)
            clean_logits_parts.append(logits); clean_score_parts.append(score)
    clean_logits = torch.cat(clean_logits_parts)
    clean_scores = torch.cat(clean_score_parts)

    attacks = []
    if attack_name in {"pgd", "adaptive-pgd"}:
        candidates = []
        weights = [None] if attack_name == "pgd" else adaptive_lambdas
        for weight_index, weight in enumerate(weights):
            batch_candidates = []
            for start_idx in range(0, n_samples, 16):
                x = originals[start_idx:start_idx + 16]
                y = labels[start_idx:start_idx + 16]
                batch_candidates.append(pgd_attack(
                    model, regressor, payload, x, y, dataset_name, method_cfg,
                    eps, steps, eps / 4.0, weight, seed=int(config["seed"]) + weight_index * 101 + start_idx,
                ))
            candidate = torch.cat(batch_candidates)
            with torch.no_grad():
                logits, scores = [], []
                for start_idx in range(0, n_samples, 16):
                    out, score = differentiable_score(
                        model, regressor, payload, candidate[start_idx:start_idx + 16], dataset_name, method_cfg
                    )
                    logits.append(out); scores.append(score)
            candidates.append((candidate, torch.cat(logits), torch.cat(scores)))
        if attack_name == "pgd":
            chosen = candidates[0]
        else:
            best_x = originals.clone()
            best_logits = clean_logits.clone()
            best_scores = clean_scores.clone()
            best_rank = torch.full((n_samples,), -float("inf"), device=device)
            clean_correct = clean_logits.argmax(1).eq(labels)
            for candidate, logits, scores in candidates:
                success = clean_correct & logits.argmax(1).ne(labels)
                rank = torch.where(success, -scores, F.cross_entropy(logits, labels, reduction="none"))
                improved = rank > best_rank
                best_x[improved], best_logits[improved], best_scores[improved] = candidate[improved], logits[improved], scores[improved]
                best_rank[improved] = rank[improved]
            chosen = (best_x, best_logits, best_scores)
        adv, adv_logits, adv_scores = chosen
        norm = (adv - originals).abs().flatten(1).amax(1)
        if float(norm.max()) > eps + 1e-6 or float(adv.min()) < 0 or float(adv.max()) > 1:
            raise ValueError("Generated attack violates raw pixel bounds")
        attack_metrics = metrics(clean_scores, adv_scores, clean_logits, adv_logits, labels, threshold)
        attack_metrics["max_linf"] = float(norm.max())
        attacks.append({"name": attack_name, "metrics": attack_metrics,
                        "adversarial": adv.cpu(), "logits": adv_logits.cpu(), "scores": adv_scores.cpu()})
    elif attack_name == "autoattack":
        import torchattacks
        attack = torchattacks.AutoAttack(
            model, norm="Linf", eps=eps, version="standard",
            n_classes=int(config["model"].get("num_classes", 10)), verbose=False,
        )
        adv_parts = []
        for start_idx in range(0, n_samples, 16):
            adv_parts.append(attack(originals[start_idx:start_idx + 16], labels[start_idx:start_idx + 16]))
            print(f"AutoAttack processed={min(start_idx + 16, n_samples)}/{n_samples}", flush=True)
        adv = torch.cat(adv_parts)
        adv_logits_parts, adv_score_parts = [], []
        with torch.no_grad():
            for start_idx in range(0, n_samples, 16):
                logits, score = differentiable_score(
                    model, regressor, payload, adv[start_idx:start_idx + 16], dataset_name, method_cfg
                )
                adv_logits_parts.append(logits); adv_score_parts.append(score)
        adv_logits, adv_scores = torch.cat(adv_logits_parts), torch.cat(adv_score_parts)
        norm = (adv - originals).abs().flatten(1).amax(1)
        if float(norm.max()) > eps + 1e-6 or float(adv.min()) < 0 or float(adv.max()) > 1:
            raise ValueError("AutoAttack violates raw pixel bounds")
        attack_metrics = metrics(clean_scores, adv_scores, clean_logits, adv_logits, labels, threshold)
        attack_metrics["max_linf"] = float(norm.max())
        attacks.append({"name": attack_name, "metrics": attack_metrics,
                        "adversarial": adv.cpu(), "logits": adv_logits.cpu(), "scores": adv_scores.cpu()})
    else:
        raise ValueError(attack_name)

    out_dir = run_dir / "attacks" / f"{split}_{attack_name}_{n_samples}_{round(eps * 255)}px"
    out_dir.mkdir(parents=True, exist_ok=False)
    source_snapshot = out_dir / "attack_runner_snapshot.py"
    source_snapshot.write_bytes(Path(__file__).read_bytes())
    rows = []
    for attack_result in attacks:
        name, result = attack_result["name"], attack_result["metrics"]
        adversarial = attack_result["adversarial"]
        adv_logits, adv_scores = attack_result["logits"], attack_result["scores"]
        for i in range(n_samples):
            rows.append({
                "id": int(ids[i]), "label": int(labels[i]),
                "clean_prediction": int(clean_logits[i].argmax()),
                "adversarial_prediction": int(adv_logits[i].argmax()),
                "clean_correct": bool(clean_logits[i].argmax() == labels[i]),
                "attack_success": bool(clean_logits[i].argmax() == labels[i] and adv_logits[i].argmax() != labels[i]),
                "clean_score": float(clean_scores[i]), "adversarial_score": float(adv_scores[i]),
                "detected": bool(adv_scores[i] > threshold),
                "linf": float((adversarial[i].to(device) - originals[i]).abs().max()),
            })
        torch.save({"ids": ids, "labels": labels.cpu(), "originals": originals.cpu(),
                    "clean_logits": clean_logits.cpu(), "clean_scores": clean_scores.cpu(),
                    "adversarial": adversarial, "adversarial_logits": adv_logits,
                    "adversarial_scores": adv_scores, "threshold": threshold},
                   out_dir / f"{name}.pt")
    interpretation = (
        "Exploratory target-domain-calibrated evaluation on disjoint calibration and attack subsets; "
        "the underlying source test dataset was already inspected during method iteration."
        if calibration_report else
        "Development subset only. Standard attacks do not optimize the detector score; adaptive PGD explicitly optimizes misclassification and score evasion."
    )
    report = {
        "scope": calibration_report["scope"] if calibration_report else "development attack diagnostic; not final evaluation",
        "dataset": dataset_name, "model": classifier_meta,
        "detector_run": str(run_dir), "detector_threshold": threshold,
        "attack_runner_sha256": sha256_file(source_snapshot),
        "split": split, "sample_count": n_samples, "attack": attack_name,
        "target_domain_calibration": calibration_report is not None,
        "calibration_ids_sha256": calibration_report.get("calibration_id_sha256") if calibration_report else None,
        "evaluation_ids_sha256": calibration_report.get("evaluation_id_sha256") if calibration_report else None,
        "epsilon_linf": eps, "steps": steps if attack_name != "autoattack" else "standard AutoAttack",
        "elapsed_seconds": time.perf_counter() - start,
        "metrics": attacks[0]["metrics"], "rows": rows,
        "interpretation": interpretation,
    }
    save_json(out_dir / "metrics.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--attack", choices=["pgd", "autoattack", "adaptive-pgd"], required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--epsilon", type=float, default=8 / 255)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--adaptive-lambdas", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--split", choices=["selection", "test"], default="selection")
    parser.add_argument("--calibration-json", type=Path, default=None)
    args = parser.parse_args()
    run_path = resolve_path(args.run_dir)
    evaluate(run_path, args.attack, args.limit, args.epsilon, args.steps,
             args.adaptive_lambdas, args.split,
             resolve_path(args.calibration_json) if args.calibration_json else None)


if __name__ == "__main__":
    main()
