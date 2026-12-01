"""Exploratory paired analysis of classifier changes under the existing mild probes.

This script does not fit a detector or select a threshold. It reports whether
probe-induced prediction/logit changes separate clean and attacked development
examples, including a clean-only empirical 5% operating point for diagnosis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies" / "sar_layer_fusion"))
from advdetect.utils.artifacts import choose_device, save_json
from advdetect.utils.config import load_config
from run_probe_response import load_model, probe_images, stage_forward


def js_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    log_a, log_b = F.log_softmax(logits_a, dim=-1), F.log_softmax(logits_b, dim=-1)
    p, q = log_a.exp(), log_b.exp()
    log_m = torch.logaddexp(log_a, log_b) - np.log(2.0)
    return 0.5 * ((p * (log_a - log_m)).sum(-1) + (q * (log_b - log_m)).sum(-1))


@torch.inference_mode()
def measure(model, images, dataset_name, specs, batch_size, device):
    collected = {"prediction_change": [], "js": [], "logit_rms": [], "margin_change": []}
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device)
        base_logits, _ = stage_forward(model, x, dataset_name)
        base_pred = base_logits.argmax(1)
        base_prob = F.softmax(base_logits, dim=-1)
        base_margin = base_logits.topk(2, dim=-1).values.diff(dim=-1).abs().squeeze(-1)
        per_view = {key: [] for key in collected}
        for spec in specs:
            view, _ = probe_images(x, spec)
            view_logits, _ = stage_forward(model, view, dataset_name)
            view_prob = F.softmax(view_logits, dim=-1)
            view_margin = view_logits.topk(2, dim=-1).values.diff(dim=-1).abs().squeeze(-1)
            per_view["prediction_change"].append(base_pred.ne(view_logits.argmax(1)).float())
            per_view["js"].append(js_divergence(base_logits, view_logits))
            per_view["logit_rms"].append((base_prob - view_prob).square().mean(1).sqrt())
            per_view["margin_change"].append((base_margin - view_margin).abs())
        for key in collected:
            collected[key].append(torch.stack(per_view[key], dim=1).cpu())
    return {key: torch.cat(value, dim=0) for key, value in collected.items()}


def summarize(clean, attacked, success, threshold_fpr=0.05):
    result = {"successful_attack_count": int(success.sum()), "sample_count": int(len(success))}
    for key in clean:
        c = clean[key].float().mean(1).numpy()
        a = attacked[key].float().mean(1).numpy()
        c, a = c[success.numpy()], a[success.numpy()]
        y = np.r_[np.zeros_like(c), np.ones_like(a)]
        scores = np.r_[c, a]
        cutoff = float(np.quantile(c, 1 - threshold_fpr, method="higher"))
        result[key] = {
            "clean_median": float(np.median(c)), "attack_median": float(np.median(a)),
            "clean_p95": float(np.quantile(c, 0.95)), "attack_p95": float(np.quantile(a, 0.95)),
            "clean_only_threshold_95": cutoff,
            "clean_fpr_at_empirical_threshold": float((c > cutoff).mean()),
            "attack_detection_at_empirical_threshold": float((a > cutoff).mean()),
            "paired_attack_greater_fraction": float((a > c).mean()),
            "clean_vs_attack_auroc": float(roc_auc_score(y, scores)) if np.unique(scores).size > 1 else 0.5,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("attack_file", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = load_config(run_dir / "config.yaml")
    dataset_name = config["dataset"]["name"]
    device = choose_device(config.get("device", "auto"))
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    model, _ = load_model(config, dataset_name, device)
    detector = torch.load(run_dir / "probe_response_detector.pt", map_location="cpu", weights_only=True)
    attack = torch.load(args.attack_file, map_location="cpu", weights_only=True)
    originals = attack["originals"].float()
    adversarial = attack["adversarial"].float()
    labels = attack["labels"].long()
    # Recompute all predictions in batches; successful means clean-correct and
    # adversarially misclassified, matching the attack reports.
    clean_pred, adv_pred = [], []
    for start in range(0, len(originals), args.batch_size):
        x, xa = originals[start:start + args.batch_size].to(device), adversarial[start:start + args.batch_size].to(device)
        clean_pred.append(stage_forward(model, x, dataset_name)[0].argmax(1).cpu())
        adv_pred.append(stage_forward(model, xa, dataset_name)[0].argmax(1).cpu())
    clean_pred, adv_pred = torch.cat(clean_pred), torch.cat(adv_pred)
    success = clean_pred.eq(labels) & adv_pred.ne(labels)
    specs = detector["probes"]
    clean_metrics = measure(model, originals, dataset_name, specs, args.batch_size, device)
    attack_metrics = measure(model, adversarial, dataset_name, specs, args.batch_size, device)
    report = {
        "scope": "exploratory paired development-set mechanism diagnostic; not final evaluation",
        "dataset": dataset_name, "attack_file": str(args.attack_file.resolve()),
        "attack_successes": int(success.sum()), "sample_count": len(success),
        "views": specs,
        "probe_prediction_change_rate_clean": clean_metrics["prediction_change"].mean(0).tolist(),
        "probe_prediction_change_rate_attack": attack_metrics["prediction_change"].mean(0).tolist(),
        "metrics_on_successful_attacks": summarize(clean_metrics, attack_metrics, success),
    }
    output = args.output or args.attack_file.with_name("probe_decision_shift.json")
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
