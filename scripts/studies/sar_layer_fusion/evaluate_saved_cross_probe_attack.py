"""Score an already generated paired attack tensor with the V5 detector."""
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
from run_probe_response import load_model, make_loaders, stage_forward, probe_images, response_rms
from run_cross_probe_response import CrossProbeRegressor


@torch.inference_mode()
def score_batch(model, regressor, payload, images, dataset_name, batch_size=16):
    device = images.device
    bins = int(payload["spatial_bins"])
    scores, logits_rows = [], []
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size]
        clean_logits, clean_features = stage_forward(model, x, dataset_name)
        condition = torch.cat([
            F.adaptive_avg_pool2d(clean_features[index], 1).flatten(1)
            for index in range(3)
        ], dim=1)
        sources, targets, params = [], [], []
        for spec in payload["probes"]:
            view, sigma = probe_images(x, spec)
            _, features = stage_forward(model, view, dataset_name)
            sources.append(torch.cat([
                response_rms(clean_features[0] - features[0], bins),
                response_rms(clean_features[1] - features[1], bins),
            ], dim=1))
            targets.append(torch.cat([
                response_rms(clean_features[2] - features[2], bins),
                response_rms(clean_features[3] - features[3], bins),
            ], dim=1))
            params.append(x.new_tensor([sigma / min(x.shape[-2:]), float(spec["blend"])])
                          .view(1, 2).expand(len(x), -1))
        errors = []
        for source_index, target_index in ((0, 1), (1, 0)):
            model_input = torch.cat((
                condition, sources[source_index], params[source_index], params[target_index]
            ), dim=1)
            standardized_x = (model_input - payload["input_mean"].to(device)) / payload["input_std"].to(device)
            prediction = regressor(standardized_x)
            standardized_y = (targets[target_index] - payload["target_mean"].to(device)) / payload["target_std"].to(device)
            element_errors = (prediction - standardized_y).square()
            errors.append(element_errors.reshape(len(x), 2, 4).mean(-1))
        # Four components: two target stages for each cross-probe direction.
        scores.append(torch.cat(errors, dim=1))
        logits_rows.append(clean_logits)
    return torch.cat(scores), torch.cat(logits_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("attack_file", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = load_config(run_dir / "config.yaml")
    dataset_name = config["dataset"]["name"]
    device = choose_device(config.get("device", "auto"))
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    model, classifier_meta = load_model(config, dataset_name, device)
    payload = torch.load(run_dir / "cross_probe_detector.pt", map_location="cpu", weights_only=True)
    first_weight = payload["state_dict"]["network.0.weight"]
    regressor = CrossProbeRegressor(
        int(first_weight.shape[1]), int(payload["target_mean"].numel()),
        [int(value) for value in payload["hidden_dims"]],
    ).to(device)
    regressor.load_state_dict(payload["state_dict"], strict=True)
    regressor.eval()
    pair = torch.load(args.attack_file, map_location="cpu", weights_only=True)
    clean = pair["originals"].float().to(device)
    adv = pair["adversarial"].float().to(device)
    labels = pair["labels"].long().to(device)
    clean_components, clean_logits = score_batch(model, regressor, payload, clean, dataset_name, args.batch_size)
    adv_components, adv_logits = score_batch(model, regressor, payload, adv, dataset_name, args.batch_size)
    loaders, _, _ = make_loaders(config, dataset_name)
    calibration_images = []
    for batch_images, _, _ in loaders["calibration"]:
        calibration_images.append(batch_images)
    calibration_images = torch.cat(calibration_images).float().to(device)
    calibration_components, _ = score_batch(model, regressor, payload, calibration_images, dataset_name, args.batch_size)
    correct = clean_logits.argmax(1).eq(labels)
    success = correct & adv_logits.argmax(1).ne(labels)
    calibrations = {"mean": calibration_components.mean(1), "max": calibration_components.max(1).values}
    clean_scores = {"mean": clean_components.mean(1), "max": clean_components.max(1).values}
    adv_scores = {"mean": adv_components.mean(1), "max": adv_components.max(1).values}
    aggregation_metrics = {}
    for name in ("mean", "max"):
        threshold = float(torch.quantile(calibrations[name], 0.95, interpolation="higher"))
        auc_y = torch.cat((torch.zeros(int(success.sum())), torch.ones(int(success.sum())))).numpy()
        auc_scores = torch.cat((clean_scores[name][success], adv_scores[name][success])).cpu().numpy()
        aggregation_metrics[name] = {
            "threshold": threshold,
            "calibration_fpr": float((calibrations[name] > threshold).float().mean()),
            "clean_correct_fpr": float((clean_scores[name][correct] > threshold).float().mean()),
            "successful_attack_detection_rate": float((adv_scores[name][success] > threshold).float().mean()),
            "successful_attack_bypass_rate": float((adv_scores[name][success] <= threshold).float().mean()),
            "clean_vs_successful_attack_auroc": float(roc_auc_score(auc_y, auc_scores)) if success.any() else None,
            "clean_score_mean_success_subset": float(clean_scores[name][success].mean()) if success.any() else None,
            "attack_score_mean": float(adv_scores[name][success].mean()) if success.any() else None,
        }
    report = {
        "scope": "exploratory paired development-set attack diagnostic; not final evaluation",
        "dataset": dataset_name, "attack_file": str(args.attack_file.resolve()),
        "classifier": classifier_meta, "detector_run": str(run_dir),
        "aggregation_metrics": aggregation_metrics,
        "sample_count": int(len(labels)),
        "clean_correct": int(correct.sum()), "successful_attacks": int(success.sum()),
        "max_linf": float((adv - clean).abs().flatten(1).amax(1).max()),
    }
    output = args.attack_file.with_name("cross_probe_v5_metrics.json")
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
