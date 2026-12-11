"""Train the CIFAR-100 classifiers and cache classifier evaluation images."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchattacks
from filelock import FileLock
from torch import nn
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from advdetect.attacks import build_attack
from advdetect.datasets.cifar import IndexedSubset, build_data
from advdetect.models import load_classifier
from advdetect.models.backbones import build_classifier
from advdetect.utils.artifacts import choose_device, save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path

DEFAULT_CONFIG = "configs/experiments/studies/cifar100/classifiers_and_attacks.yaml"


def atomic_write(path, value, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    writer(temporary, value)
    temporary.replace(path)


def atomic_torch_save(path, value):
    atomic_write(path, value, lambda target, payload: torch.save(payload, target))


def save_array(path, values):
    with path.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def predict(model, loader, device):
    return torch.cat([model(x.to(device)).argmax(1).cpu() for x, _, _ in loader]).numpy()


def make_train_loader(data, training, batch_size, device, seed):
    source = copy.copy(data.source)
    source.transform = transforms.Compose([
        transforms.RandomCrop(32, padding=training["random_crop_padding"], padding_mode="reflect"),
        transforms.RandomHorizontalFlip(training["horizontal_flip_probability"]),
        transforms.ToTensor(),
    ])
    augmented = IndexedSubset(source, data.indices, data.split)
    workers = int(training["num_workers"])
    return torch.utils.data.DataLoader(
        augmented, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
        num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0,
    )


def train(config, name, model_config, data, manifest, device, output, source_hashes):
    settings = config["training"]
    model_settings = settings["models"][name]
    checkpoint = Path(model_config["checkpoint"])
    latest = checkpoint.with_name(name + ".resume.pt")
    report = output / name / "classifier.json"
    model_spec = {key: value for key, value in model_config.items() if key != "checkpoint"}
    binding = stable_hash({
        "model": model_spec, "training": {k: v for k, v in settings.items() if k != "models"},
        "model_training": model_settings, "seed": config["seed"], "device": str(device),
        "split": manifest, "sources": source_hashes, "torch": str(torch.__version__),
    })
    if report.is_file():
        completed = read_json(report)
        if completed["binding"] != binding or completed["checkpoint_sha256"] != sha256_file(checkpoint):
            raise ValueError(f"Existing classifier has a different training identity: {report}")
        clean_path = report.with_name("clean_predictions.int64.npy")
        if completed["clean_predictions_sha256"] != sha256_file(clean_path):
            raise ValueError(f"Stored clean predictions differ: {clean_path}")
        print(f"{name} classifier already complete", flush=True)
        return completed

    seed_everything(config["seed"])
    model = build_classifier(
        arch=model_spec["arch"], in_channels=3, num_classes=model_spec["num_classes"],
        normalize_input=True, input_mean=tuple(model_spec["input_mean"]),
        input_std=tuple(model_spec["input_std"]),
    ).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=model_settings["lr"],
                                  weight_decay=settings["weight_decay"])
    amp = settings["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
    train_loader = make_train_loader(data["fit"], settings, model_settings["batch_size"], device, config["seed"])
    val_loader = torch.utils.data.DataLoader(data["selection"], batch_size=model_settings["batch_size"])
    start, history = 0, []
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["binding"] != binding:
            raise ValueError(f"Existing resume file has a different training identity: {latest}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, history = state["epoch"], state["history"]
        del state
    best_acc = -1.0
    if checkpoint.is_file():
        best = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if best["training_binding"] != binding:
            raise ValueError(f"Existing checkpoint has a different training identity: {checkpoint}")
        best_acc = best["metrics"]["selection_accuracy"]
        del best
    targets = np.asarray(data["selection"].source.targets)[data["selection"].indices]
    epochs, warmup = settings["epochs"], settings["warmup_epochs"]
    for epoch in range(start, epochs):
        started = time.perf_counter()
        train_loader.generator.manual_seed(config["seed"] + epoch)
        lr_multiplier = ((epoch + 1) / warmup if epoch < warmup else
                         0.5 * (1 + math.cos(math.pi * (epoch - warmup) / (epochs - warmup))))
        optimizer.param_groups[0]["lr"] = model_settings["lr"] * lr_multiplier
        model.train()
        totals = torch.zeros(2, device=device)
        for images, labels, _ in train_loader:
            images = images.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals[0] += loss.detach() * len(labels)
            totals[1] += logits.detach().argmax(1).eq(labels).sum()
        train_loss, train_correct = totals.tolist()
        selection_acc = float(np.mean(predict(model.eval(), val_loader, device) == targets))
        row = {"epoch": epoch + 1, "train_loss": train_loss / len(data["fit"]),
               "train_accuracy": train_correct / len(data["fit"]), "selection_accuracy": selection_acc,
               "seconds": round(time.perf_counter() - started, 2)}
        print(f"{name} {json.dumps(row)}", flush=True)
        history.append(row)
        if selection_acc > best_acc:
            best_acc = selection_acc
            atomic_torch_save(checkpoint, {
                "format": "ccde_classifier_v1", "model": model.state_dict(), "epoch": epoch + 1,
                "config": {"classifier": model_spec}, "metrics": {"selection_accuracy": selection_acc},
                "training_binding": binding,
            })
        atomic_torch_save(latest, {"binding": binding, "model": model.state_dict(),
                                  "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                  "epoch": epoch + 1, "history": history})

    del model, optimizer, scaler
    model, meta = load_classifier({"model": model_config}, device)
    clean_loader = torch.utils.data.DataLoader(data["test"], batch_size=model_settings["batch_size"])
    clean = predict(model, clean_loader, device)
    labels = np.asarray(data["test"].source.targets)[data["test"].indices]
    clean_path = report.with_name("clean_predictions.int64.npy")
    atomic_write(clean_path, clean, save_array)
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
              "clean_predictions_sha256": sha256_file(clean_path),
              "binding": binding, "best_epoch": meta["epoch"], "selection_accuracy": best_acc,
              "test_correct": int(np.sum(clean == labels)), "test_total": len(labels),
              "test_accuracy": float(np.mean(clean == labels)), "epochs": history}
    atomic_write(report, result, save_json)
    latest.unlink(missing_ok=True)
    print(f"{name} clean test: {result['test_correct']}/{result['test_total']}", flush=True)
    return result


def cache_attack(config, name, attack_name, model, classifier, data, manifest, device, output, source_hashes):
    settings = config["attacks"][attack_name]
    attack_config = {"name": attack_name, **{k: v for k, v in settings.items() if k != "batch_size"}}
    batch_size = settings["batch_size"]
    test_data = data["test"]
    indices = np.asarray(test_data.indices, dtype=np.int64)
    labels = np.asarray(test_data.source.targets, dtype=np.int64)[indices]
    clean = np.load(output / name / "clean_predictions.int64.npy")
    if clean.shape != labels.shape:
        raise ValueError(f"Clean predictions and test labels differ for {name}")
    binding = {
        "classifier_sha256": classifier["checkpoint_sha256"],
        "data_sha256": manifest["data_sha256"]["test"], "split_sha256": manifest["splits"]["test"]["sha256"],
        "attack": attack_config, "batch_size": batch_size, "seed": config["seed"],
        "torch_version": str(torch.__version__), "torchattacks_version": torchattacks.__version__,
        "device": str(device), "sources": source_hashes,
    }
    directory = resolve_path(config["paths"]["attacks"]) / name / f"{attack_name}_{stable_hash(binding)[:12]}.stream"
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "manifest.json"
    image_path = directory / "adv_images.float32.bin"
    pred_path = directory / "adversarial_predictions.int64.npy"
    shape = (len(test_data), 3, 32, 32)
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
        if (metadata["binding"] != binding or metadata["shape"] != list(shape)
                or image_path.stat().st_size != math.prod(shape) * np.dtype(np.float32).itemsize):
            raise ValueError(f"Wrong cache identity or size: {directory}")
        for filename, expected in (("indices.int64.npy", indices), ("labels.int64.npy", labels),
                                   ("clean_predictions.int64.npy", clean)):
            if not np.array_equal(np.load(directory / filename), expected):
                raise ValueError(f"Cached {filename} differs: {directory}")
        if metadata["status"] == "complete":
            if (metadata["completed_samples"] != len(labels)
                    or metadata["predictions_sha256"] != sha256_file(pred_path)):
                raise ValueError(f"Incomplete cache or changed predictions: {directory}")
            print(f"{name} {attack_name} cache already complete", flush=True)
            return {"path": str(directory), **metadata["metrics"]}
    else:
        for filename, values in (("indices.int64.npy", indices), ("labels.int64.npy", labels),
                                 ("clean_predictions.int64.npy", clean)):
            np.save(directory / filename, values)
        np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.int64, shape=labels.shape).flush()
        np.memmap(image_path, dtype=np.float32, mode="w+", shape=shape).flush()
        metadata = {"format": "advdetect_attack_stream_v1", "binding": binding, "status": "writing",
                    "dtype": "float32", "shape": list(shape), "batch_size": batch_size,
                    "total_batches": math.ceil(len(labels) / batch_size), "completed_samples": 0,
                    "completed_batches": 0, "checkpoint": classifier["checkpoint"]}
        atomic_write(metadata_path, metadata, save_json)

    cursor = metadata["completed_samples"]
    if not 0 <= cursor <= len(labels) or (cursor != len(labels) and cursor % batch_size):
        raise ValueError(f"Invalid cache progress: {directory}")
    stream = np.memmap(image_path, dtype=np.float32, mode="r+", shape=shape)
    predictions = np.load(pred_path, mmap_mode="r+")
    if predictions.shape != labels.shape or predictions.dtype != np.int64:
        raise ValueError(f"Invalid cache prediction shape or dtype: {directory}")
    pending = IndexedSubset(test_data.source, test_data.indices[cursor:], "attack")
    attack = build_attack(model, attack_config) if attack_name != "autoattack" else None
    for batch, (images, y, ids) in enumerate(torch.utils.data.DataLoader(pending, batch_size=batch_size)):
        seeded = config["seed"] + cursor
        seed_everything(seeded)
        if attack_name == "autoattack":
            attack = build_attack(model, {**attack_config, "seed": attack_config["seed"] + cursor})
        x, y = images.to(device), y.to(device)
        with torch.enable_grad():
            adv = attack(x, y).detach()
        if (not torch.isfinite(adv).all() or adv.min() < 0 or adv.max() > 1
                or (adv - x).abs().max() > attack_config["epsilon"] + 1e-6):
            raise ValueError(f"Invalid image range or perturbation budget: {directory}, offset {cursor}")
        end = cursor + len(y)
        if not np.array_equal(ids.numpy(), indices[cursor:end]):
            raise ValueError(f"Attack loader IDs differ: {directory}, offset {cursor}")
        stream[cursor:end] = adv.cpu().numpy()
        with torch.no_grad():
            predictions[cursor:end] = model(adv).argmax(1).cpu().numpy()
        stream.flush()
        predictions.flush()
        cursor = end
        metadata.update(completed_samples=cursor, completed_batches=math.ceil(cursor / batch_size))
        atomic_write(metadata_path, metadata, save_json)
        if batch % 25 == 0 or cursor == len(labels):
            print(f"{name} {attack_name}: {cursor}/{len(labels)}", flush=True)
    clean_ok, adv_ok = clean == labels, predictions == labels
    eligible, successful = int(clean_ok.sum()), int(np.sum(clean_ok & ~adv_ok))
    metrics = {"num_samples": len(labels), "clean_correct": eligible, "successes": successful,
               "success_rate_on_clean_correct": successful / eligible if eligible else None,
               "accuracy_on_all_outputs": float(np.mean(adv_ok))}
    del predictions, stream
    metadata.update(status="complete", metrics=metrics, predictions_sha256=sha256_file(pred_path))
    atomic_write(metadata_path, metadata, save_json)
    return {"path": str(directory), **metrics}


def run(config, output):
    config_path = output / "config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError(f"Existing run uses a different config: {config_path}")
    atomic_write(config_path, config, save_json)
    torch.set_num_threads(config["cpu_threads"])
    device = choose_device(config["device"])
    data, manifest = build_data(config)
    atomic_write(output / "splits.json", manifest, save_json)
    source_paths = ("scripts/training/cifar100/run_benchmark.py", "src/advdetect/models/backbones.py",
                    "src/advdetect/attacks/standard/library.py")
    sources = {path: sha256_file(ROOT / path) for path in source_paths}
    models, results = {}, {}
    for name, settings in config["training"]["models"].items():
        checkpoint = resolve_path(config["paths"]["checkpoints"]) / f"{name}.pt"
        models[name] = {**config["model"], "arch": settings["arch"], "checkpoint": str(checkpoint)}
        results[name] = {"classifier": train(config, name, models[name], data, manifest, device, output, sources),
                         "attacks": {}}
        atomic_write(output / "summary.json", results, save_json)
    for attack_name in config["attacks"]:
        for name, model_config in models.items():
            model, _ = load_classifier({"model": model_config}, device)
            results[name]["attacks"][attack_name] = cache_attack(
                config, name, attack_name, model, results[name]["classifier"],
                data, manifest, device, output, sources,
            )
            atomic_write(output / "summary.json", results, save_json)
            del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    output = resolve_path(config["paths"]["output"])
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".run.lock", timeout=0):
        run(config, output)


if __name__ == "__main__":
    main()
