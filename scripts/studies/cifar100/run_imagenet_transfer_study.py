"""Resume CIFAR-100 transfer training, frozen-cache evaluation, and comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.utils.artifacts import save_json
from advdetect.utils.config import load_config, resolve_path
from scripts.training.cifar100.run_benchmark import atomic_write, read_json
from scripts.training.cifar100.train_imagenet_transfer import DEFAULT


def command(script, args, track_run=None):
    process = subprocess.Popen([sys.executable, "-X", "utf8", "-u", str(ROOT / script), *args],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding="utf-8", errors="replace")
    with process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if track_run and line.startswith("RUN_DIR="):
                track_run(Path(line.removeprefix("RUN_DIR=").strip()))
        status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, process.args)


def run(config_path, output):
    state_path = output / "study_state.json"
    state = read_json(state_path) if state_path.is_file() else {}
    options = ["--config", str(config_path)]
    command("scripts/training/cifar100/train_imagenet_transfer.py", options)

    def record(directory):
        state["detector_run"] = str(directory)
        atomic_write(state_path, state, save_json)

    detector = Path(state["detector_run"]) if "detector_run" in state else None
    complete = detector and (detector / "metadata.json").is_file() and (
        read_json(detector / "metadata.json")["status"] == "evaluation_complete")
    if not complete:
        reuse = ["--reuse-partial", str(detector)] if detector and (detector / "inputs.json").is_file() else []
        command("scripts/studies/cifar100/evaluate_detectors.py", [*options, *reuse], track_run=record)
    command("scripts/studies/cifar100/compare_imagenet_transfer.py", [
        *options, "--new-detector-run", state["detector_run"], "--output", str(output / "comparison"),
    ])
    state["status"] = "complete"
    atomic_write(state_path, state, save_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    args = parser.parse_args()
    config_path = resolve_path(args.config)
    output = resolve_path(load_config(config_path)["paths"]["output"])
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".study.lock", timeout=0):
        run(config_path, output)


if __name__ == "__main__":
    main()
