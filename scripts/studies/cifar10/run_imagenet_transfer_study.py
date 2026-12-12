"""Run or resume the CIFAR-10 ImageNet transfer and frozen detector study."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

from filelock import FileLock
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import build_data
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.cifar100.run_imagenet_transfer_study import command
from scripts.training.cifar100.run_benchmark import atomic_write, cache_attack, read_json
from scripts.training.cifar100.train_imagenet_transfer import fine_tune


DEFAULT = "configs/experiments/studies/cifar10/imagenet_transfer.yaml"
RUNNER = "scripts/studies/cifar10/run_imagenet_transfer_study.py"


def train_and_cache(config, output):
    config_path = output / "config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError(f"Conflicting run at {config_path}")
    atomic_write(config_path, config, save_json)
    torch.set_num_threads(config["cpu_threads"])
    device = choose_device(config["device"])
    data, manifest = build_data(config)
    atomic_write(output / "splits.json", manifest, save_json)
    source_files = (
        RUNNER, "scripts/training/cifar100/train_imagenet_transfer.py",
        "scripts/training/cifar100/run_benchmark.py", "src/advdetect/models/backbones.py",
        "src/advdetect/attacks/standard/library.py",
    )
    sources = {name: sha256_file(ROOT / name) for name in source_files}
    summary = output / "summary.json"
    results = read_json(summary) if summary.is_file() else {}
    specifications = {}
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
            result = cache_attack(config, name, attack, model, results[name]["classifier"], data, manifest,
                                  device, output, sources)
            results[name]["attacks"][attack] = result
            atomic_write(summary, results, save_json)
            del model


def study(config_path, output):
    state_path = output / "study_state.json"
    state = read_json(state_path) if state_path.is_file() else {}
    options = ["--config", str(config_path)]
    command(RUNNER, [*options, "--train-only"])

    def record(directory):
        state.update(status="scoring", detector_run=str(directory))
        atomic_write(state_path, state, save_json)

    prior = Path(state["detector_run"]) if "detector_run" in state else None
    prior_status = (prior / "metadata.json") if prior else None
    if prior_status is None or not prior_status.is_file() or read_json(prior_status)["status"] != "evaluation_complete":
        reuse = ["--reuse-partial", str(prior)] if prior and (prior / "inputs.json").is_file() else []
        command("scripts/studies/cifar100/evaluate_detectors.py", [*options, *reuse], track_run=record)
    command("scripts/studies/cifar10/report_imagenet_transfer.py", [
        *options, "--detector-run", state["detector_run"], "--output", str(output / "report"),
    ])
    state["status"] = "complete"
    atomic_write(state_path, state, save_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    config_path = resolve_path(args.config)
    config = load_config(config_path)
    output = resolve_path(config["paths"]["output"])
    output.mkdir(parents=True, exist_ok=True)
    lock = ".run.lock" if args.train_only else ".study.lock"
    with FileLock(output / lock, timeout=0):
        if args.train_only:
            train_and_cache(config, output)
        else:
            study(config_path, output)


if __name__ == "__main__":
    main()
