"""Normal-only pilot for probe-conditioned cross-stage response prediction.

This exploratory entrypoint deliberately does not modify or reuse the LR detector.
It fits a small predictor on clean fit data, selects its epoch and score scales on
normal selection data, calibrates one threshold on a separate normal split, and
reports clean response predictability on the untouched evaluation split.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
from advdetect.datasets.cifar import build_data, make_loader, stratified_partition
from advdetect.datasets.mstar import validate_mstar_dataset, validate_classifier_dataset
from advdetect.models.classifier import load_classifier
from advdetect.utils.artifacts import (
    choose_device, create_run, finish_run, save_json, seed_everything, sha256_file,
)
from advdetect.utils.config import load_config, resolve_path


class MstarClassifier(nn.Module):
    """One-channel torchvision ResNet18 exposing four post-stage feature maps."""

    def __init__(self, checkpoint: dict[str, Any]) -> None:
        super().__init__()
        classes = checkpoint["class_names"]
        self.backbone = models.resnet18(weights=None, num_classes=len(classes))
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.register_buffer("input_mean", torch.tensor([checkpoint["normalization_mean"]]).view(1, 1, 1, 1))
        self.register_buffer("input_std", torch.tensor([checkpoint["normalization_std"]]).view(1, 1, 1, 1))
        self.classes = classes
        self.load_state_dict({
            **{f"backbone.{key}": value for key, value in checkpoint["state_dict"].items()},
            "input_mean": self.input_mean,
            "input_std": self.input_std,
        }, strict=True)

    def forward_with_stages(self, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.backbone.conv1((images - self.input_mean) / self.input_std)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        stage_maps = []
        for stage in (self.backbone.layer1, self.backbone.layer2,
                      self.backbone.layer3, self.backbone.layer4):
            x = stage(x)
            stage_maps.append(x)
        logits = self.backbone.fc(self.backbone.avgpool(x).flatten(1))
        return logits, stage_maps

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_with_stages(images)[0]


class IndexedImageFolder(Dataset):
    def __init__(self, root: Path) -> None:
        validate_mstar_dataset(Path(root).parent)
        self.dataset = datasets.ImageFolder(
            root,
            transform=transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
            ]),
        )
        self.classes = self.dataset.classes
        self.targets = [label for _, label in self.dataset.samples]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return image, label, index


class ResponseRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int,
                 conditional_variance: bool = False) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.conditional_variance = conditional_variance
        dims = [input_dim, *hidden_dims, output_dim * (2 if conditional_variance else 1)]
        layers: list[nn.Module] = []
        for left, right in zip(dims[:-2], dims[1:-1]):
            layers.extend((nn.Linear(left, right), nn.GELU()))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return images
    radius = max(1, int(np.ceil(3.0 * sigma)))
    coordinates = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = images.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    padded = F.pad(images, (radius, radius, 0, 0), mode="reflect")
    blurred = F.conv2d(padded, horizontal, groups=channels)
    padded = F.pad(blurred, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(padded, vertical, groups=channels)


def probe_images(images: torch.Tensor, spec: dict[str, float]) -> tuple[torch.Tensor, float]:
    sigma = float(spec["sigma_fraction"]) * min(images.shape[-2:])
    blur = gaussian_blur(images, sigma)
    alpha = float(spec["blend"])
    # Convex mixing preserves the declared raw input range without a hard clamp.
    return images + alpha * (blur - images), sigma


def stage_forward(model: nn.Module, images: torch.Tensor, dataset_name: str):
    if dataset_name == "mstar_soc":
        return model.forward_with_stages(images)
    return model.forward_features(images)


def response_rms(delta: torch.Tensor, bins: int) -> torch.Tensor:
    # Average squared response over channels and each fixed spatial bin before sqrt.
    return F.adaptive_avg_pool2d(delta.square(), (bins, bins)).mean(dim=1).clamp_min(1e-12).sqrt().flatten(1)


@torch.inference_mode()
def extract_response_rows(model, loader, device, dataset_name, method_cfg):
    model.eval()
    specs = method_cfg["probes"]
    bins = int(method_cfg["spatial_bins"])
    inputs_all, targets_all, metadata_all = [], [], []
    for images, labels, ids in loader:
        images = images.to(device, non_blocking=True)
        clean_logits, clean_features = stage_forward(model, images, dataset_name)
        # Condition on clean stage1-3 context; the target is still the response
        # caused by the probe, so no probe-induced target leaks into its input.
        pooled_state = torch.cat([
            F.adaptive_avg_pool2d(clean_features[index], 1).flatten(1)
            for index in range(3)
        ], dim=1)
        view_inputs, view_targets, probe_predictions = [], [], []
        for spec in specs:
            view, sigma = probe_images(images, spec)
            logits, features = stage_forward(model, view, dataset_name)
            probe_predictions.append(logits.argmax(1))
            src_response = torch.cat([
                response_rms(clean_features[0] - features[0], bins),
                response_rms(clean_features[1] - features[1], bins),
            ], dim=1)
            target_response = torch.cat([
                response_rms(clean_features[2] - features[2], bins),
                response_rms(clean_features[3] - features[3], bins),
            ], dim=1)
            height = min(images.shape[-2:])
            params = torch.tensor(
                [sigma / height, float(spec["blend"])], device=device, dtype=images.dtype
            ).view(1, 2).expand(len(images), -1)
            view_inputs.append(torch.cat((pooled_state, src_response, params), dim=1))
            view_targets.append(target_response)
        inputs_all.append(torch.stack(view_inputs, dim=1).cpu())
        targets_all.append(torch.stack(view_targets, dim=1).cpu())
        metadata_all.append({
            "ids": ids.cpu(), "labels": labels.cpu(),
            "clean_prediction": clean_logits.argmax(1).cpu(),
            "probe_predictions": torch.stack(probe_predictions).cpu(),
        })
    return torch.cat(inputs_all), torch.cat(targets_all), metadata_all


def make_mstar_data(config):
    root = resolve_path(config["dataset"]["root"])
    fit = IndexedImageFolder(root / config["dataset"]["fit_split"])
    development = IndexedImageFolder(root / config["dataset"]["development_split"])
    evaluation = IndexedImageFolder(root / config["dataset"]["evaluation_split"])
    if fit.classes != development.classes or fit.classes != evaluation.classes:
        raise ValueError("MSTAR split class orders differ")
    selection_indices, calibration_indices = stratified_partition(
        development.targets,
        int(len(development) - int(config["dataset"]["calibration_size"])),
        int(config["dataset"]["split_seed"]),
    )
    splits = {"fit": fit, "selection": Subset(development, selection_indices),
              "calibration": Subset(development, calibration_indices), "test": evaluation}
    manifest = {
        "dataset": "mstar_soc", "fit_source": config["dataset"]["fit_split"],
        "development_source": config["dataset"]["development_split"],
        "evaluation_source": config["dataset"]["evaluation_split"],
        "classes": fit.classes,
        "sizes": {name: len(dataset) for name, dataset in splits.items()},
        "selection_indices_in_development": selection_indices,
        "calibration_indices_in_development": calibration_indices,
        "test_ids": [sample_id for sample_id, _ in evaluation.dataset.samples],
    }
    return splits, manifest, fit.classes


def load_model(config, dataset_name, device):
    checkpoint_path = resolve_path(config["model"]["checkpoint"])
    if dataset_name == "mstar_soc":
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_classifier_dataset(payload, resolve_path(config['dataset']['root']))
        model = MstarClassifier(payload)
        metadata = {
            "architecture": payload["architecture"], "best_epoch": payload["best_epoch"],
            "validation_accuracy": payload["best_validation_accuracy"],
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "normalization_mean": payload["normalization_mean"],
            "normalization_std": payload["normalization_std"],
        }
    else:
        model, metadata = load_classifier(config, device)
        metadata["checkpoint_sha256"] = sha256_file(checkpoint_path)
    model.to(device).eval().requires_grad_(False)
    return model, metadata


def make_loaders(config, dataset_name):
    if dataset_name == "mstar_soc":
        splits, manifest, classes = make_mstar_data(config)
        loaders = {
            name: DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=False,
                             num_workers=int(config.get("num_workers", 0)),
                             pin_memory=torch.cuda.is_available())
            for name, dataset in splits.items()
        }
        return loaders, manifest, classes
    splits, manifest = build_data(config)
    return {name: make_loader(dataset, config) for name, dataset in splits.items()}, manifest, None


def flatten_views(inputs: torch.Tensor, targets: torch.Tensor):
    return inputs.reshape(-1, inputs.shape[-1]), targets.reshape(-1, targets.shape[-1])


def standardize_fit(train_x, train_y):
    x_mean, x_std = train_x.mean(0), train_x.std(0, unbiased=False).clamp_min(1e-6)
    y_mean, y_std = train_y.mean(0), train_y.std(0, unbiased=False).clamp_min(1e-6)
    return x_mean, x_std, y_mean, y_std


def fit_regressor(train_x, train_y, selection_x, selection_y, method_cfg, device):
    x_mean, x_std, y_mean, y_std = standardize_fit(train_x, train_y)
    train_x = (train_x - x_mean) / x_std
    train_y = (train_y - y_mean) / y_std
    selection_x = (selection_x - x_mean) / x_std
    selection_y = (selection_y - y_mean) / y_std
    hidden_dims = [int(value) for value in method_cfg["hidden_dims"]]
    conditional_variance = bool(method_cfg.get("conditional_variance", False))
    model = ResponseRegressor(
        train_x.shape[-1], hidden_dims, train_y.shape[-1], conditional_variance
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(method_cfg["learning_rate"]),
        weight_decay=float(method_cfg["weight_decay"]),
    )
    batch_size = 512 if train_x.shape[0] > 10000 else 256
    best_state, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    history = []
    for epoch in range(1, int(method_cfg["epochs"]) + 1):
        model.train()
        permutation = torch.randperm(len(train_x))
        train_loss = 0.0
        for start in range(0, len(permutation), batch_size):
            indices = permutation[start:start + batch_size]
            x = train_x[indices].to(device)
            y = train_y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            if conditional_variance:
                mean, log_variance = prediction.chunk(2, dim=-1)
                log_variance = log_variance.clamp(-6.0, 4.0)
                loss = 0.5 * (log_variance + (y - mean).square() * torch.exp(-log_variance)).mean()
            else:
                loss = F.mse_loss(prediction, y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(indices)
        model.eval()
        with torch.inference_mode():
            prediction = model(selection_x.to(device))
            if conditional_variance:
                mean, log_variance = prediction.chunk(2, dim=-1)
                log_variance = log_variance.clamp(-6.0, 4.0)
                val_loss = float((0.5 * (
                    log_variance + (selection_y.to(device) - mean).square()
                    * torch.exp(-log_variance)
                ).mean()).cpu())
            else:
                val_loss = float(F.mse_loss(prediction, selection_y.to(device)).cpu())
        train_loss /= len(train_x)
        objective_name = "gaussian_nll" if conditional_variance else "mse"
        history.append({"epoch": epoch, "fit_objective": train_loss,
                        "selection_objective": val_loss, "objective_name": objective_name})
        print(f"epoch={epoch:03d} fit_{objective_name}={train_loss:.5f} "
              f"selection_{objective_name}={val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= int(method_cfg["patience"]):
            break
    if best_state is None:
        raise RuntimeError("Regressor did not produce a finite selection checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, (x_mean, x_std, y_mean, y_std), history, best_epoch, best_loss


@torch.inference_mode()
def raw_errors(model, normalizers, inputs, targets, device):
    x_mean, x_std, y_mean, y_std = normalizers
    flat_x, flat_y = flatten_views(inputs, targets)
    standardized_x = (flat_x - x_mean) / x_std
    standardized_y = (flat_y - y_mean) / y_std
    predictions = []
    for start in range(0, len(flat_x), 2048):
        predictions.append(model(standardized_x[start:start + 2048].to(device)).cpu())
    prediction = torch.cat(predictions)
    if model.conditional_variance:
        mean, log_variance = prediction.chunk(2, dim=-1)
        log_variance = log_variance.clamp(-6.0, 4.0)
        element_score = log_variance + (mean - standardized_y).square() * torch.exp(-log_variance)
    else:
        element_score = (prediction - standardized_y).square()
    per_view = element_score.reshape(len(inputs), inputs.shape[1], -1)
    errors = torch.stack([
        per_view[..., :4].mean(-1), per_view[..., 4:].mean(-1)
    ], dim=-1).reshape(len(inputs), -1)
    return errors


def summarize_metadata(metadata, rows):
    labels = torch.cat([row["labels"] for row in rows]).long()
    clean = torch.cat([row["clean_prediction"] for row in rows]).long()
    probes = torch.cat([row["probe_predictions"] for row in rows], dim=1).long()
    return {
        "sample_count": int(len(labels)), "clean_correct": int(clean.eq(labels).sum()),
        "probe_prediction_change_rate": [float(probes[i].ne(clean).float().mean()) for i in range(probes.shape[0])],
        "probe_correctness": [float(probes[i].eq(labels).float().mean()) for i in range(probes.shape[0])],
    }


def main_run(config, directory, dataset_name):
    started = time.perf_counter()
    seed_everything(int(config["seed"]))
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    torch.backends.cudnn.benchmark = False
    device = choose_device(config.get("device", "auto"))
    loaders, manifest, classes = make_loaders(config, dataset_name)
    save_json(directory / "splits.json", manifest)
    (directory / "entrypoint_snapshot.py").write_bytes(Path(__file__).read_bytes())
    model, classifier_meta = load_model(config, dataset_name, device)
    model_hash_before = classifier_meta["checkpoint_sha256"]
    method_cfg = config["method"]
    extracted = {}
    for split in ("fit", "selection", "calibration", "test"):
        print(f"extracting split={split} n={len(loaders[split].dataset)}", flush=True)
        extracted[split] = extract_response_rows(
            model, loaders[split], device, dataset_name, method_cfg
        )
    fit_x, fit_y, fit_meta = extracted["fit"]
    sel_x, sel_y, sel_meta = extracted["selection"]
    fit_x_flat, fit_y_flat = flatten_views(fit_x, fit_y)
    sel_x_flat, sel_y_flat = flatten_views(sel_x, sel_y)
    regressor, normalizers, history, best_epoch, best_selection_mse = fit_regressor(
        fit_x_flat, fit_y_flat, sel_x_flat, sel_y_flat, method_cfg, device
    )
    save_json(directory / "regressor_history.json", history)

    errors = {}
    score_scaling = {}
    for split, (inputs, targets, metadata) in extracted.items():
        component_errors = raw_errors(regressor, normalizers, inputs, targets, device)
        errors[split] = component_errors
    if bool(method_cfg.get("conditional_variance", False)):
        selection_components = errors["selection"]
        component_mean = selection_components.mean(0)
        component_std = selection_components.std(0, unbiased=False).clamp_min(1e-3)
    else:
        selection_components = torch.log(errors["selection"].clamp_min(1e-12))
        component_mean = selection_components.mean(0)
        component_std = selection_components.std(0, unbiased=False).clamp_min(1e-3)
    score_scaling = {"component_mean": component_mean.tolist(), "component_std": component_std.tolist()}
    scores = {
        split: (((value - component_mean) / component_std).max(1).values if bool(method_cfg.get("conditional_variance", False))
                else ((torch.log(value.clamp_min(1e-12)) - component_mean) / component_std).max(1).values)
        for split, value in errors.items()
    }
    cal_scores = scores["calibration"]
    target_fpr = float(method_cfg["calibration_fpr"])
    threshold = float(torch.quantile(cal_scores, 1.0 - target_fpr, interpolation="higher"))

    summaries = {}
    score_rows = {}
    for split, (_, _, metadata) in extracted.items():
        summary = summarize_metadata(classifier_meta, metadata)
        split_scores = scores[split]
        split_errors = errors[split]
        summary.update({
            "response_score_mean": float(split_scores.mean()),
            "response_score_median": float(split_scores.median()),
            "response_score_p95": float(torch.quantile(split_scores, 0.95)),
            "stage_probe_component_mean": split_errors.mean(0).tolist(),
            "component_score_type": "conditional_gaussian_nll" if method_cfg.get("conditional_variance") else "standardized_response_mse",
            "threshold_rejection_rate": float(split_scores.gt(threshold).float().mean()),
        })
        summaries[split] = summary
        score_rows[split] = {
            "scores": split_scores.tolist(),
            "component_scores": split_errors.tolist(),
            "labels": torch.cat([row["labels"] for row in metadata]).tolist(),
            "ids": torch.cat([row["ids"] for row in metadata]).tolist(),
            "clean_prediction": torch.cat([row["clean_prediction"] for row in metadata]).tolist(),
            "probe_predictions": torch.cat([row["probe_predictions"] for row in metadata], dim=1).T.tolist(),
        }

    torch.save({
        "state_dict": {key: value.cpu() for key, value in regressor.state_dict().items()},
        "input_mean": normalizers[0], "input_std": normalizers[1],
        "target_mean": normalizers[2], "target_std": normalizers[3],
        "score_scaling": score_scaling, "threshold": threshold,
        "probes": method_cfg["probes"], "hidden_dims": method_cfg["hidden_dims"],
        "conditional_variance": bool(method_cfg.get("conditional_variance", False)),
        "classifier_sha256": model_hash_before,
    }, directory / "probe_response_detector.pt")
    save_json(directory / "normal_metrics.json", {
        "stage": method_cfg["purpose"],
        "score_type": "conditional_gaussian_standardized_innovation" if method_cfg.get("conditional_variance") else "standardized_prediction_error",
        "not_a_final_detection_claim": True,
        "dataset": dataset_name, "classifier": classifier_meta,
        "best_epoch": best_epoch, "best_selection_objective": best_selection_mse,
        "selection_objective_name": "gaussian_nll" if method_cfg.get("conditional_variance") else "mse",
        "calibration_target_fpr": target_fpr, "calibration_threshold": threshold,
        "splits": summaries, "elapsed_seconds": time.perf_counter() - started,
        "interpretation": "This pilot tests normal response learnability and clean false-rejection transfer only; no attack-detection conclusion is supported.",
    })
    save_json(directory / "per_split_scores.json", score_rows)
    if sha256_file(resolve_path(config["model"]["checkpoint"])) != model_hash_before:
        raise ValueError("Classifier checkpoint hash changed during the experiment")
    finish_run(directory, "complete", stage=method_cfg["purpose"],
               elapsed_seconds=time.perf_counter() - started)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    dataset_name = config["dataset"]["name"]
    run_dir = create_run(config, "probe-response-" + dataset_name)
    print(f"run={run_dir}", flush=True)
    try:
        main_run(config, run_dir, dataset_name)
    except Exception as exc:
        finish_run(run_dir, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
