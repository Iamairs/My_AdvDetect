from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.datasets.mstar import validate_mstar_dataset
from advdetect.models.mstar import build_mstar_classifier
from advdetect.utils.config import load_config, resolve_path

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def image_statistics(dataset: datasets.ImageFolder) -> tuple[float, float]:
    values = []
    for path, _ in dataset.samples:
        with Image.open(path) as image:
            arr = np.asarray(image, dtype=np.float32) / 255.0
        values.append((float(arr.mean()), float(np.mean(arr * arr))))
    mean = float(np.mean([item[0] for item in values]))
    second_moment = float(np.mean([item[1] for item in values]))
    std = max(float(np.sqrt(max(second_moment - mean * mean, 0.0))), 1e-6)
    return mean, std


def train_augmentations(config: dict, image_size: int) -> list:
    shift = config.get("max_shift_pixels", 0)
    brightness = config.get("brightness", 0.0)
    contrast = config.get("contrast", 0.0)
    transform = []
    if shift:
        crop = transforms.RandomCrop(image_size, padding=shift, padding_mode="reflect")
        transform.append(transforms.RandomApply([crop], p=config.get("shift_probability", 1.0)))
    if brightness or contrast:
        jitter = transforms.ColorJitter(brightness=brightness, contrast=contrast)
        transform.append(transforms.RandomApply([jitter], p=config.get("jitter_probability", 1.0)))
    return transform


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             class_names: list[str], predictions_path: Path | None = None) -> dict[str, Any]:
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    labels_seen, predictions_seen = [], []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            total_loss += criterion(logits, labels.to(device, non_blocking=True))
            labels_seen.append(labels)
            predictions_seen.append(logits.argmax(dim=1))
    labels = torch.cat(labels_seen)
    predictions = torch.cat(predictions_seen).cpu()
    if predictions_path is not None:
        with predictions_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "label", "prediction"])
            for (path, _), label, prediction in zip(
                loader.dataset.samples, labels.tolist(), predictions.tolist(), strict=True
            ):
                writer.writerow([Path(path).relative_to(loader.dataset.root).as_posix(), label, prediction])
    total = len(labels)
    correct = int((predictions == labels).sum())
    class_total = torch.bincount(labels, minlength=len(class_names))
    class_correct = torch.bincount(labels[predictions == labels], minlength=len(class_names))
    per_class = {
        name: {
            "correct": int(class_correct[index]),
            "total": int(class_total[index]),
            "accuracy": int(class_correct[index]) / max(int(class_total[index]), 1),
        }
        for index, name in enumerate(class_names)
    }
    return {
        "loss": float(total_loss) / max(total, 1),
        "accuracy": correct / max(total, 1),
        "correct": correct,
        "total": total,
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a grayscale MSTAR SOC classifier.")
    parser.add_argument("--config", default="configs/models/mstar/mstar_resnet18.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-dir", default=None, help="Write a study's checkpoint, predictions and metrics here.")
    args = parser.parse_args()
    config_path = resolve_path(args.config)
    config = load_config(config_path)
    repo_root = ROOT
    dataset_root = resolve_path(config["dataset"]["converted_root"])
    conversion = validate_mstar_dataset(dataset_root)
    output_root = repo_root / "outputs" / "mstar_training"
    checkpoint_root = repo_root / "checkpoints" / "classifiers" / "mstar"
    if not (dataset_root / "conversion_manifest.json").is_file():
        raise FileNotFoundError(
            f"Converted dataset missing at {dataset_root}; run scripts/training/mstar/convert_mstar_raw.py first"
        )
    dataset_manifest_sha256 = hashlib.sha256((dataset_root / 'conversion_manifest.json').read_bytes()).hexdigest()

    training_cfg = config["training"]
    evaluate_test = training_cfg.get("evaluate_test", True)
    seed = int(training_cfg["seed"])
    seed_everything(seed)
    requested_device = args.device or training_cfg["device"]
    device = torch.device(
        "cuda" if requested_device == "auto" and torch.cuda.is_available()
        else "cpu" if requested_device == "auto" else requested_device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    mixed_precision = training_cfg.get("mixed_precision", False)
    if mixed_precision and device.type != "cuda":
        raise ValueError("This mixed-precision training configuration requires CUDA")
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
        print(f"Training on {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print("Training on CPU", flush=True)

    base_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])
    raw_train = datasets.ImageFolder(dataset_root / "train", transform=base_transform)
    if not raw_train.samples:
        raise ValueError("No converted training images found")
    class_names = raw_train.classes
    expected_classes = config["dataset"].get("class_names")
    if expected_classes and class_names != expected_classes:
        raise ValueError(f"Unexpected classes: {class_names}; expected {expected_classes}")
    mean, std = image_statistics(raw_train)
    normalize = transforms.Normalize((mean,), (std,))
    grayscale, to_tensor = transforms.Grayscale(1), transforms.ToTensor()
    train_transform = transforms.Compose([
        grayscale,
        *train_augmentations(training_cfg.get("augmentation", {}), int(config["dataset"]["image_size"])),
        to_tensor,
        normalize,
    ])
    evaluation_transform = transforms.Compose([grayscale, to_tensor, normalize])
    train_set = datasets.ImageFolder(dataset_root / "train", transform=train_transform)
    val_set = datasets.ImageFolder(dataset_root / "val", transform=evaluation_transform)
    if train_set.classes != val_set.classes:
        raise ValueError("Class directory ordering differs between training and validation")
    validation_paths = training_cfg.get("validation_paths")
    if validation_paths is not None:
        positions = {Path(path).relative_to(val_set.root).as_posix(): index
                     for index, (path, _) in enumerate(val_set.samples)}
        if not validation_paths or len(validation_paths) != len(set(validation_paths)):
            raise ValueError("Configured validation subset must contain unique samples")
        val_set = Subset(val_set, [positions[path] for path in validation_paths])

    batch_size = args.batch_size or int(training_cfg["batch_size"])
    workers = int(training_cfg["num_workers"])
    common_loader = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    shuffle_seed = training_cfg.get("shuffle_seed")
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, generator=generator, **common_loader)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **common_loader)
    if evaluate_test:
        test_set = datasets.ImageFolder(dataset_root / "test", transform=evaluation_transform)
        if test_set.classes != class_names:
            raise ValueError("Class directory ordering differs between training and test")
        test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common_loader)

    model_name = config['model']['architecture']
    architecture = f'{model_name}_gray_mstar'
    image_size = int(config['dataset']['image_size'])
    model = build_mstar_classifier(architecture, len(class_names), image_size)
    memory_format = torch.channels_last if mixed_precision else torch.contiguous_format
    model = model.to(device, memory_format=memory_format)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    epochs = args.epochs or int(training_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=mixed_precision)

    run_dir = resolve_path(args.run_dir) if args.run_dir else output_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = run_dir.name
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    if args.run_dir:
        checkpoint_root = run_dir
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_root / f"mstar_{model_name.removeprefix('torchvision_')}_{run_id}_best.pt"
    history: list[dict[str, Any]] = []
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    started = time.time()
    run_config = {
        "config": config,
        "config_path": str(config_path),
        "dataset_root": str(dataset_root),
        "dataset_version": conversion.get('dataset_version', 'legacy_unversioned'),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "class_names": class_names,
        "class_to_index": train_set.class_to_idx,
        "train_count": len(train_set),
        "validation_count": len(val_set),
        "test_count": len(test_set) if evaluate_test else None,
        "normalization_mean": mean,
        "normalization_std": std,
        "model": architecture,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Counts train/val/test={len(train_set)}/{len(val_set)}/{run_config['test_count']}; "
        f"classes={class_names}; mean/std={mean:.6f}/{std:.6f}; epochs={epochs}; batch={batch_size}; "
        f"mixed_precision={mixed_precision}; architecture={architecture}; RUN_ID={run_id}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        seen = 0
        correct = torch.zeros((), dtype=torch.long, device=device)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True, memory_format=memory_format)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed_precision):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach().to(torch.float64) * labels.numel()
            seen += labels.numel()
            correct += (logits.detach().argmax(dim=1) == labels).sum()
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, class_names)
        row = {
            "epoch": epoch,
            "train_loss": float(loss_sum) / max(seen, 1),
            "train_accuracy": int(correct) / max(seen, 1),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.time() - started,
        }
        history.append(row)
        (run_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"epoch {epoch:03d}/{epochs} train loss={row['train_loss']:.4f} "
            f"acc={row['train_accuracy']:.4f} val loss={row['val_loss']:.4f} "
            f"acc={row['val_accuracy']:.4f} lr={row['learning_rate']:.6g}",
            flush=True,
        )
        loss_breaks_tie = (training_cfg.get("validation_loss_tiebreak", False)
                           and val_metrics["accuracy"] == best_val_accuracy
                           and val_metrics["loss"] < best_val_loss)
        if val_metrics["accuracy"] > best_val_accuracy or loss_breaks_tie:
            best_val_accuracy = val_metrics["accuracy"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "architecture": architecture,
                    "dataset_version": run_config['dataset_version'],
                    "dataset_manifest_sha256": dataset_manifest_sha256,
                    "class_names": class_names,
                    "class_to_index": train_set.class_to_idx,
                    "normalization_mean": mean,
                    "normalization_std": std,
                    "image_size": image_size,
                    "best_epoch": best_epoch,
                    "best_validation_accuracy": best_val_accuracy,
                    "best_validation_loss": best_val_loss,
                    "seed": seed,
                    "training_config": run_config,
                },
                best_path,
            )

    result = {
        "run_id": run_id,
        "architecture": architecture,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "best_validation_loss": best_val_loss,
        "checkpoint": str(best_path),
    }
    if evaluate_test:
        checkpoint = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        predictions = run_dir / "test_predictions.csv" if args.run_dir else None
        result["test"] = evaluate(model, test_loader, device, class_names, predictions)
    result["elapsed_seconds"] = time.time() - started
    (run_dir / "final_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
