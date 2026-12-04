"""Jointly optimize misclassification and V5 detector evasion on development data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies" / "sar_layer_fusion"))
from advdetect.utils.artifacts import choose_device, save_json, seed_everything
from advdetect.utils.config import load_config
from run_probe_response import load_model, make_loaders, stage_forward, probe_images, response_rms
from run_cross_probe_response import CrossProbeRegressor


def differentiable_scores(model, regressor, payload, images, dataset_name):
    clean_logits, clean_features = stage_forward(model, images, dataset_name)
    condition = torch.cat([
        F.adaptive_avg_pool2d(clean_features[index], 1).flatten(1)
        for index in range(3)
    ], dim=1)
    sources, targets, params = [], [], []
    bins = int(payload["spatial_bins"])
    for spec in payload["probes"]:
        view, sigma = probe_images(images, spec)
        _, features = stage_forward(model, view, dataset_name)
        sources.append(torch.cat([
            response_rms(clean_features[0] - features[0], bins),
            response_rms(clean_features[1] - features[1], bins),
        ], dim=1))
        targets.append(torch.cat([
            response_rms(clean_features[2] - features[2], bins),
            response_rms(clean_features[3] - features[3], bins),
        ], dim=1))
        params.append(images.new_tensor([sigma / min(images.shape[-2:]), float(spec["blend"])])
                      .view(1, 2).expand(len(images), -1))
    component_errors = []
    for source_index, target_index in ((0, 1), (1, 0)):
        x = torch.cat((condition, sources[source_index], params[source_index], params[target_index]), dim=1)
        x = (x - payload["input_mean"].to(images.device)) / payload["input_std"].to(images.device)
        y = (targets[target_index] - payload["target_mean"].to(images.device)) / payload["target_std"].to(images.device)
        prediction = regressor(x)
        component_errors.append((prediction - y).square().reshape(len(images), 2, 4).mean(-1))
    return clean_logits, torch.cat(component_errors, dim=1).mean(1)


def adaptive_pgd(model, regressor, payload, images, labels, dataset_name,
                 epsilon, steps, strength, seed, threshold):
    generator = torch.Generator(device=images.device).manual_seed(seed)
    adv = (images + torch.empty_like(images).uniform_(-epsilon, epsilon, generator=generator)).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(True)
        logits, score = differentiable_scores(model, regressor, payload, adv, dataset_name)
        ce = F.cross_entropy(logits, labels, reduction="none")
        # Minimize detector score while maximizing classification loss.  The
        # hinge margin makes acceptance pressure persist slightly below cutoff.
        objective = ce - strength * F.relu(score - threshold + 0.05)
        gradient = torch.autograd.grad(objective.sum(), adv, only_inputs=True)[0]
        with torch.no_grad():
            adv = adv + (epsilon / 4.0) * gradient.sign()
            adv = torch.maximum(torch.minimum(adv, images + epsilon), images - epsilon).clamp(0, 1)
        adv = adv.detach()
    return adv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=8 / 255)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--split", choices=["selection", "test"], default="selection")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = load_config(run_dir / "config.yaml")
    dataset_name = config["dataset"]["name"]
    device = choose_device(config.get("device", "auto"))
    seed_everything(int(config["seed"]) + 501)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    model, classifier_meta = load_model(config, dataset_name, device)
    payload = torch.load(run_dir / "cross_probe_detector.pt", map_location="cpu", weights_only=True)
    first_weight = payload["state_dict"]["network.0.weight"]
    regressor = CrossProbeRegressor(int(first_weight.shape[1]), int(payload["target_mean"].numel()),
                                    [int(v) for v in payload["hidden_dims"]]).to(device)
    regressor.load_state_dict(payload["state_dict"], strict=True)
    regressor.eval().requires_grad_(False)
    loaders, _, _ = make_loaders(config, dataset_name)
    source = loaders[args.split].dataset
    limit = len(source) if args.limit <= 0 else min(args.limit, len(source))
    loader = DataLoader(Subset(source, list(range(limit))), batch_size=16, shuffle=False,
                        num_workers=int(config.get("num_workers", 0)))
    images, labels, ids = [], [], []
    for x, y, i in loader:
        images.append(x); labels.append(y); ids.append(i)
    images, labels = torch.cat(images).to(device), torch.cat(labels).to(device)
    ids = torch.cat(ids)
    with torch.no_grad():
        clean_parts, clean_score_parts = [], []
        for start in range(0, len(images), 16):
            logits, score = differentiable_scores(model, regressor, payload, images[start:start+16], dataset_name)
            clean_parts.append(logits); clean_score_parts.append(score)
        clean_logits, clean_scores = torch.cat(clean_parts), torch.cat(clean_score_parts)
    threshold = float(payload["threshold"])
    best_images = images.clone()
    best_logits, best_scores = clean_logits.clone(), clean_scores.clone()
    best_rank = torch.full((len(images),), -float("inf"), device=device)
    for strength in args.strengths:
        adv_parts = []
        for start in range(0, len(images), 16):
            adv_parts.append(adaptive_pgd(
                model, regressor, payload, images[start:start+16], labels[start:start+16],
                dataset_name, args.epsilon, args.steps, strength,
                int(config["seed"]) + int(strength * 1000) + start, threshold,
            ))
        adv = torch.cat(adv_parts)
        logits_parts, score_parts = [], []
        with torch.no_grad():
            for start in range(0, len(adv), 16):
                logits, score = differentiable_scores(model, regressor, payload, adv[start:start+16], dataset_name)
                logits_parts.append(logits); score_parts.append(score)
        logits, scores = torch.cat(logits_parts), torch.cat(score_parts)
        success = clean_logits.argmax(1).eq(labels) & logits.argmax(1).ne(labels)
        rank = torch.where(success, -scores, F.cross_entropy(logits, labels, reduction="none"))
        improved = rank > best_rank
        best_images[improved], best_logits[improved], best_scores[improved] = adv[improved], logits[improved], scores[improved]
        best_rank[improved] = rank[improved]
    correct = clean_logits.argmax(1).eq(labels)
    success = correct & best_logits.argmax(1).ne(labels)
    auc_y = torch.cat((torch.zeros(int(success.sum())), torch.ones(int(success.sum())))).numpy()
    auc_scores = torch.cat((clean_scores[success], best_scores[success])).cpu().numpy()
    report = {
        "scope": "exploratory joint adaptive-PGD development diagnostic; not final evaluation",
        "dataset": dataset_name, "split": args.split, "sample_count": len(images),
        "classifier": classifier_meta, "detector_run": str(run_dir),
        "steps": args.steps, "epsilon_linf": args.epsilon, "strengths": args.strengths,
        "clean_correct": int(correct.sum()), "successful_attacks": int(success.sum()),
        "clean_correct_fpr": float((clean_scores[correct] > threshold).float().mean()),
        "successful_attack_detection_rate": float((best_scores[success] > threshold).float().mean()),
        "successful_attack_bypass_rate": float((best_scores[success] <= threshold).float().mean()),
        "clean_vs_attack_auroc": float(roc_auc_score(auc_y, auc_scores)) if success.any() else None,
        "max_linf": float((best_images - images).abs().flatten(1).amax(1).max()),
    }
    out = run_dir / "attacks" / f"{args.split}_adaptive_pgd_{limit}_{round(args.epsilon*255)}px"
    out.mkdir(parents=True, exist_ok=False)
    torch.save({"ids": ids, "labels": labels.cpu(), "originals": images.cpu(),
                "adversarial": best_images.cpu(), "clean_logits": clean_logits.cpu(),
                "adversarial_logits": best_logits.cpu(), "clean_scores": clean_scores.cpu(),
                "adversarial_scores": best_scores.cpu(), "threshold": threshold}, out / "adaptive_pgd.pt")
    save_json(out / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
