"""Fine-tune the existing CIFAR classifiers from shape-compatible ImageNet tensors."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import build_data
from advdetect.models import load_classifier
from advdetect.models.backbones import build_classifier
from advdetect.utils.artifacts import choose_device, save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path
from scripts.training.cifar100.run_benchmark import (
    atomic_torch_save, atomic_write, cache_attack, make_train_loader, predict, read_json, save_array,
)

DEFAULT = "configs/experiments/studies/cifar100/imagenet_transfer.yaml"


def source_weight(config, name):
    imagenet = config["training"]["imagenet"]
    filename = imagenet["files"][name]
    path = resolve_path(imagenet["root"]) / filename
    digest = sha256_file(path)
    prefix = path.stem.rsplit("-", 1)[-1]
    if not digest.startswith(prefix) or len(prefix) != 8:
        raise ValueError(f"ImageNet checkpoint checksum mismatch: {path}")
    return path, digest


def initialize(model, arch, path, digest):
    original = torch.load(path, map_location="cpu", weights_only=True)
    backbone = model.backbone
    target = backbone.state_dict()
    compatible, skipped_shapes, unused = {}, {}, []
    for source_name, tensor in original.items():
        name = source_name.replace(".downsample.", ".skip.") if arch == "cifar_resnet18" else source_name
        if name not in target:
            unused.append(source_name)
        elif tensor.shape != target[name].shape:
            skipped_shapes[name] = {"source_shape": list(tensor.shape), "cifar_shape": list(target[name].shape)}
        else:
            compatible[name] = tensor
    expected_parameters = {
        "cifar_resnet18": {"conv1.weight", "fc.weight", "fc.bias"},
        "cifar_mobilenet_v3_large": {"classifier.3.weight", "classifier.3.bias"},
        "cifar_vgg19": {"classifier.weight", "classifier.bias"},
    }
    parameters = dict(backbone.named_parameters())
    missing = set(parameters) - compatible.keys()
    if missing != expected_parameters[arch]:
        raise ValueError(f"Unexpected ImageNet coverage for {arch}: {sorted(missing)}")
    backbone.load_state_dict(compatible, strict=False)
    return missing, {
        "file": str(path), "sha256": digest,
        "transferred_state_keys": sorted(compatible), "shape_mismatches": skipped_shapes,
        "unused_source_keys": sorted(unused), "new_parameter_keys": sorted(missing),
        "transferred_parameter_elements": sum(p.numel() for key, p in parameters.items() if key in compatible),
        "total_parameter_elements": sum(p.numel() for p in parameters.values()),
    }


def fine_tune(config, name, spec, data, manifest, device, output, sources):
    settings, seed = config["training"], config["seed"]
    local = settings["models"][name]
    classifier_spec = {k: v for k, v in spec.items() if k != "checkpoint"}
    checkpoint = Path(spec["checkpoint"])
    resume = checkpoint.with_name(f"{name}.resume.pt")
    run_dir = output / name
    report_path = run_dir / "classifier.json"
    prediction_path = run_dir / "clean_predictions.int64.npy"
    weight_path, digest = source_weight(config, name)
    binding = stable_hash({"training": settings, "model": classifier_spec, "seed": seed,
                           "source_sha256": digest, "data": manifest, "code": sources,
                           "device": str(device), "torch": str(torch.__version__)})
    if report_path.is_file():
        report = read_json(report_path)
        if (report["binding"] != binding or report["checkpoint_sha256"] != sha256_file(checkpoint)
                or report["clean_predictions_sha256"] != sha256_file(prediction_path)):
            raise ValueError(f"Existing completed classifier cannot be reused: {name}")
        return report

    seed_everything(seed)
    model = build_classifier(arch=spec["arch"], in_channels=3, num_classes=spec["num_classes"],
                             normalize_input=spec["normalize_input"], input_mean=tuple(spec["input_mean"]),
                             input_std=tuple(spec["input_std"]))
    fresh, initialization = initialize(model, spec["arch"], weight_path, digest)
    atomic_write(run_dir / "initialization.json", initialization, save_json)
    print(f'{name}: transferred {initialization["transferred_parameter_elements"]:,}/'
          f'{initialization["total_parameter_elements"]:,} parameters', flush=True)
    model.to(device, memory_format=torch.channels_last)
    new_params, transferred_params = [], []
    for key, parameter in model.backbone.named_parameters():
        (new_params if key in fresh else transferred_params).append(parameter)
    base_lr = local["lr"]
    learning_rates = [base_lr * settings["imagenet"]["backbone_lr_multiplier"], base_lr]
    optimizer = torch.optim.AdamW([{"params": transferred_params}, {"params": new_params}],
                                  lr=base_lr, weight_decay=settings["weight_decay"])
    amp = settings["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
    train_loader = make_train_loader(data["fit"], settings, local["batch_size"], device, seed)
    selection_loader = torch.utils.data.DataLoader(data["selection"], batch_size=local["batch_size"])
    selection_labels = np.asarray(data["selection"].source.targets)[data["selection"].indices]
    epochs, warmup = settings["epochs"], settings["warmup_epochs"]
    stopping = settings["early_stopping"]
    best_epoch, best_accuracy, history = 0, -1.0, []
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["binding"] != binding:
            raise ValueError(f"Cannot resume a different training configuration: {resume}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        del state
    if checkpoint.is_file():
        previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if previous["training_binding"] != binding:
            raise ValueError(f"Cannot use a different checkpoint: {checkpoint}")
        best_epoch, best_accuracy = previous["epoch"], previous["metrics"]["selection_accuracy"]
        del previous

    def patience_exhausted(epoch):
        return epoch >= stopping["min_epochs"] and epoch - best_epoch >= stopping["patience_epochs"]

    for epoch in range(len(history), epochs):
        if patience_exhausted(epoch):
            break
        started = perf_counter()
        train_loader.generator.manual_seed(seed + epoch)
        progress = max(0, epoch - warmup) / (epochs - warmup)
        multiplier = (epoch + 1) / warmup if epoch < warmup else .5 * (1 + math.cos(math.pi * progress))
        for group, lr in zip(optimizer.param_groups, learning_rates, strict=True):
            group["lr"] = lr * multiplier
        model.train()
        totals = torch.zeros(2, device=device)
        for x, y, _ in train_loader:
            x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals[0] += loss.detach() * len(y)
            totals[1] += logits.detach().argmax(1).eq(y).sum()
        loss, correct = totals.tolist()
        accuracy = float(np.mean(predict(model.eval(), selection_loader, device) == selection_labels))
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at {name} epoch {epoch + 1}")
        if accuracy > best_accuracy:
            best_epoch, best_accuracy = epoch + 1, accuracy
            atomic_torch_save(checkpoint, {
                "format": "ccde_classifier_v1", "model": model.state_dict(), "epoch": best_epoch,
                "config": {"classifier": classifier_spec}, "metrics": {"selection_accuracy": best_accuracy},
                "imagenet_initialization_sha256": digest, "training_binding": binding,
            })
        history.append({"epoch": epoch + 1, "train_loss": loss / len(data["fit"]),
                        "train_accuracy": correct / len(data["fit"]), "selection_accuracy": accuracy,
                        "seconds": round(perf_counter() - started, 2)})
        atomic_torch_save(resume, {"binding": binding, "model": model.state_dict(),
                                   "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                   "history": history})
        print(f"{name} {json.dumps(history[-1])}", flush=True)

    del train_loader, model, optimizer, scaler, transferred_params, new_params
    model, _ = load_classifier({"model": spec}, device)
    clean = predict(model, torch.utils.data.DataLoader(data["test"], batch_size=local["batch_size"]), device)
    test_labels = np.asarray(data["test"].source.targets)[data["test"].indices]
    atomic_write(prediction_path, clean, save_array)
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
              "clean_predictions_sha256": sha256_file(prediction_path), "binding": binding,
              "imagenet_initialization": initialization, "best_epoch": best_epoch,
              "selection_accuracy": best_accuracy, "trained_epochs": len(history),
              "stop_reason": "early_stop" if len(history) < epochs else "epoch_limit",
              "test_correct": int(np.sum(clean == test_labels)), "test_total": len(test_labels),
              "test_accuracy": float(np.mean(clean == test_labels)), "epochs": history}
    atomic_write(report_path, result, save_json)
    resume.unlink(missing_ok=True)
    print(f"{name}: clean {result['test_correct']}/{len(test_labels)}, chosen epoch {best_epoch}", flush=True)
    return result


def run(config, output):
    config_path = output / "config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError(f"Conflicting training run: {config_path}")
    atomic_write(config_path, config, save_json)
    torch.set_num_threads(config["cpu_threads"])
    device = choose_device(config["device"])
    data, manifest = build_data(config)
    split_path = resolve_path(config["comparison"]["old_classifier_run"]) / "splits.json"
    if manifest != read_json(split_path) and not config.get("limits"):
        raise ValueError("Classifier comparison requires the original CIFAR split")
    atomic_write(output / "splits.json", manifest, save_json)
    code = ("scripts/training/cifar100/train_imagenet_transfer.py",
            "scripts/training/cifar100/run_benchmark.py", "src/advdetect/models/backbones.py",
            "src/advdetect/attacks/standard/library.py")
    sources = {file: sha256_file(ROOT / file) for file in code}
    results, specifications = {}, {}
    summary = output / "summary.json"
    if summary.is_file():
        results = read_json(summary)
    for name, settings in config["training"]["models"].items():
        checkpoint = resolve_path(config["paths"]["checkpoints"]) / f"{name}.pt"
        spec = {**config["model"], "arch": settings["arch"], "checkpoint": str(checkpoint)}
        specifications[name] = spec
        classifier = fine_tune(config, name, spec, data, manifest, device, output, sources)
        results.setdefault(name, {"attacks": {}})["classifier"] = classifier
        atomic_write(summary, results, save_json)
        gc.collect()
    for attack in config["attacks"]:
        for name, spec in specifications.items():
            model, _ = load_classifier({"model": spec}, device)
            result = cache_attack(config, name, attack, model, results[name]["classifier"],
                                  data, manifest, device, output, sources)
            results[name]["attacks"][attack] = result
            atomic_write(summary, results, save_json)
            del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    output = resolve_path(config["paths"]["output"])
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".run.lock", timeout=0):
        run(config, output)


if __name__ == "__main__":
    main()
