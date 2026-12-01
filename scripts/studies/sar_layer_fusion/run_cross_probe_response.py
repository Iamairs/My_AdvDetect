"""V5 exploratory cross-probe response consistency detector.

This is an independent prototype.  It models a different relation from the
same-probe response predictor: source response under one probe predicts target
response under the other probe, in both directions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies" / "sar_layer_fusion"))

from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from run_probe_response import (
    load_model, make_loaders, probe_images, response_rms, stage_forward,
)


class CrossProbeRegressor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int]):
        super().__init__()
        dims = [input_dim, *hidden_dims, output_dim]
        layers: list[nn.Module] = []
        for left, right in zip(dims[:-2], dims[1:-1]):
            layers.extend((nn.Linear(left, right), nn.GELU()))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@torch.inference_mode()
def extract_split(model, loader, device, dataset_name, method_cfg):
    model.eval()
    specs = method_cfg["probes"]
    if len(specs) != 2:
        raise ValueError("V5 currently requires exactly two probes")
    bins = int(method_cfg["spatial_bins"])
    rows_x, rows_y, labels, ids, predictions = [], [], [], [], []
    for images, batch_labels, batch_ids in loader:
        images = images.to(device, non_blocking=True)
        clean_logits, clean_features = stage_forward(model, images, dataset_name)
        condition = torch.cat([
            F.adaptive_avg_pool2d(clean_features[index], 1).flatten(1)
            for index in range(3)
        ], dim=1)
        sources, targets, params = [], [], []
        for spec in specs:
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
            params.append(images.new_tensor([
                sigma / min(images.shape[-2:]), float(spec["blend"])
            ]).view(1, 2).expand(len(images), -1))
        pairs_x, pairs_y = [], []
        for source_index, target_index in ((0, 1), (1, 0)):
            pairs_x.append(torch.cat((condition, sources[source_index], params[source_index], params[target_index]), dim=1))
            pairs_y.append(targets[target_index])
        rows_x.append(torch.stack(pairs_x, dim=1).cpu())
        rows_y.append(torch.stack(pairs_y, dim=1).cpu())
        labels.append(batch_labels.cpu())
        ids.append(batch_ids.cpu())
        predictions.append(clean_logits.argmax(1).cpu())
    return {
        "inputs": torch.cat(rows_x), "targets": torch.cat(rows_y),
        "labels": torch.cat(labels), "ids": torch.cat(ids),
        "clean_prediction": torch.cat(predictions),
    }


def flatten(rows):
    return rows["inputs"].reshape(-1, rows["inputs"].shape[-1]), rows["targets"].reshape(-1, rows["targets"].shape[-1])


def standardize(train_x, train_y):
    return (
        train_x.mean(0), train_x.std(0, unbiased=False).clamp_min(1e-6),
        train_y.mean(0), train_y.std(0, unbiased=False).clamp_min(1e-6),
    )


def fit_model(train_x, train_y, selection_x, selection_y, method_cfg, device):
    x_mean, x_std, y_mean, y_std = standardize(train_x, train_y)
    train_x, train_y = (train_x - x_mean) / x_std, (train_y - y_mean) / y_std
    selection_x, selection_y = (selection_x - x_mean) / x_std, (selection_y - y_mean) / y_std
    model = CrossProbeRegressor(
        train_x.shape[-1], train_y.shape[-1], [int(v) for v in method_cfg["hidden_dims"]]
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(method_cfg["learning_rate"]), weight_decay=float(method_cfg["weight_decay"]))
    batch_size = min(512, max(64, len(train_x) // 8))
    best_state, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    history = []
    for epoch in range(1, int(method_cfg["epochs"]) + 1):
        model.train()
        order = torch.randperm(len(train_x))
        total = 0.0
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            prediction = model(train_x[index].to(device))
            loss = F.mse_loss(prediction, train_y[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
        model.eval()
        with torch.inference_mode():
            selection_loss = float(F.mse_loss(model(selection_x.to(device)), selection_y.to(device)).cpu())
        total /= len(train_x)
        history.append({"epoch": epoch, "fit_mse": total, "selection_mse": selection_loss})
        print(f"epoch={epoch:03d} fit_mse={total:.6f} selection_mse={selection_loss:.6f}", flush=True)
        if selection_loss < best_loss - 1e-7:
            best_loss, best_epoch, stale = selection_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= int(method_cfg["patience"]):
            break
    if best_state is None:
        raise RuntimeError("cross-probe regressor did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model.eval(), (x_mean, x_std, y_mean, y_std), history, best_epoch, best_loss


@torch.inference_mode()
def score_rows(model, normalizers, rows, device):
    x_mean, x_std, y_mean, y_std = normalizers
    x, y = flatten(rows)
    prediction = []
    for start in range(0, len(x), 2048):
        prediction.append(model(((x[start:start + 2048] - x_mean) / x_std).to(device)).cpu())
    prediction = torch.cat(prediction)
    errors = (prediction - (y - y_mean) / y_std).square().mean(1)
    return errors.reshape(len(rows["inputs"]), 2).mean(1)


def summarize(rows, scores, threshold=None):
    result = {
        "sample_count": len(scores),
        "clean_correct": int(rows["clean_prediction"].eq(rows["labels"]).sum()),
        "score_mean": float(scores.mean()), "score_p95": float(torch.quantile(scores, 0.95)),
    }
    if threshold is not None:
        result["rejection_rate"] = float(scores.gt(threshold).float().mean())
    return result


def main_run(config, directory):
    started = time.perf_counter()
    seed_everything(int(config["seed"]))
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    device = choose_device(config.get("device", "auto"))
    dataset_name = config["dataset"]["name"]
    loaders, manifest, _ = make_loaders(config, dataset_name)
    save_json(directory / "splits.json", manifest)
    (directory / "entrypoint_snapshot.py").write_bytes(Path(__file__).read_bytes())
    model, classifier_meta = load_model(config, dataset_name, device)
    extracted = {}
    # This iteration has already exhausted the official test sources for method
    # development. Do not load their images or scores again.
    for split in ("fit", "selection", "calibration"):
        print(f"extracting split={split} n={len(loaders[split].dataset)}", flush=True)
        extracted[split] = extract_split(model, loaders[split], device, dataset_name, config["method"])
    fit_x, fit_y = flatten(extracted["fit"])
    sel_x, sel_y = flatten(extracted["selection"])
    regressor, normalizers, history, best_epoch, best_loss = fit_model(
        fit_x, fit_y, sel_x, sel_y, config["method"], device
    )
    scores = {split: score_rows(regressor, normalizers, rows, device) for split, rows in extracted.items()}
    threshold = float(torch.quantile(scores["calibration"], 0.95, interpolation="higher"))
    payload = {
        "state_dict": {key: value.cpu() for key, value in regressor.state_dict().items()},
        "input_mean": normalizers[0], "input_std": normalizers[1],
        "target_mean": normalizers[2], "target_std": normalizers[3],
        "hidden_dims": config["method"]["hidden_dims"], "probes": config["method"]["probes"],
        "spatial_bins": config["method"]["spatial_bins"], "threshold": threshold,
        "classifier_sha256": classifier_meta["checkpoint_sha256"],
    }
    torch.save(payload, directory / "cross_probe_detector.pt")
    save_json(directory / "regressor_history.json", history)
    save_json(directory / "normal_metrics.json", {
        "scope": "exploratory normal-fit and selection diagnostic; no attack claim",
        "dataset": dataset_name, "classifier": classifier_meta,
        "best_epoch": best_epoch, "best_selection_mse": best_loss,
        "threshold": threshold,
        "splits": {name: summarize(extracted[name], scores[name], threshold) for name in extracted},
        "elapsed_seconds": time.perf_counter() - started,
    })
    score_rows_json = {
        name: {"ids": rows["ids"].tolist(), "labels": rows["labels"].tolist(),
               "clean_prediction": rows["clean_prediction"].tolist(), "scores": scores[name].tolist()}
        for name, rows in extracted.items()
    }
    save_json(directory / "per_split_scores.json", score_rows_json)
    finish_run(directory, "complete", elapsed_seconds=time.perf_counter() - started)
    print(json.dumps({"run": str(directory), "threshold": threshold, "normal_metrics": json.loads((directory / "normal_metrics.json").read_text(encoding="utf-8"))}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    directory = create_run(config, "cross-probe-response-" + config["dataset"]["name"])
    print(f"run={directory}", flush=True)
    try:
        main_run(config, directory)
    except Exception as exc:
        finish_run(directory, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
