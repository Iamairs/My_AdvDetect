"""Complete paired rendering-study archives and evaluate frozen detector settings."""
from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from filelock import FileLock

from advdetect.utils.artifacts import create_run, sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mstar_render_comparison.evaluate import evaluate_all
from scripts.studies.mstar_render_comparison.run import read_json, write_json
from scripts.studies.mstar_render_comparison.report import render_report


def run(config, smoke):
    study = load_config(config["study_config"])
    output = resolve_path(study["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    trained_root = resolve_path(config.get("trained_root", study["output_root"]))
    if trained_root != output:
        source_split = (trained_root / "validation_split.json").read_bytes()
        target_split = output / "validation_split.json"
        if target_split.is_file() and target_split.read_bytes() != source_split:
            raise ValueError("Output directory contains a different validation split")
        target_split.write_bytes(source_split)
    cache = resolve_path(config["cache_root"])
    cache.mkdir(parents=True, exist_ok=True)
    # A separate journal keeps small timing pilots out of the final archives.
    suffix = "_smoke" if smoke else ""
    journal_path = output / f"{config.get('journal_name', 'attack_completion')}{suffix}.json"
    generator = ROOT / "scripts/studies/sar_benchmark/generate_standard_attacks.py"
    trained = {
        name: {variant: trained_root / f"train_{name}_{variant}" for variant in config["variants"]}
        for name in config["models"]
    }
    checkpoints = {
        f"{variant}/{name}": read_json(folder / "final_metrics.json")["checkpoint"]
        for name, variants in trained.items() for variant, folder in variants.items()
    }
    binding = {
        "config": config, "smoke": smoke,
        "checkpoint_sha256": {name: sha256_file(resolve_path(path)) for name, path in checkpoints.items()},
        "generator_sha256": sha256_file(generator),
        "attack_factory_sha256": sha256_file(ROOT / "src/advdetect/attacks/standard/library.py"),
    }
    if config.get("postprocess"):
        binding["postprocess_sha256"] = sha256_file(resolve_path(config["postprocess"]))
        binding["aspect_config_snapshot"] = load_config(config["aspect_config"])
        binding["postprocess_sources_sha256"] = {
            relative: sha256_file(ROOT / relative) for relative in (
                "research/r036_mstar_aspect_subspace/replay_linear.py",
                "research/r036_mstar_aspect_subspace/evaluate_aspect.py",
                "research/r036_mstar_aspect_subspace/prepare_features.py",
            )
        }
        binding["baseline_sha256"] = {
            config[key]: sha256_file(resolve_path(config[key]))
            for key in ("baseline_results", "baseline_clean")
        }
    with FileLock(journal_path.with_suffix(".lock"), timeout=0):
        if journal_path.is_file():
            journal = read_json(journal_path)
            if journal["binding"] != binding:
                raise ValueError("Attack completion settings or classifier identities changed")
        else:
            journal = {"binding": binding, "archives": {}, "status": "running"}
            write_json(journal_path, journal)
        prior = {}
        if not smoke and config.get("reuse_journal"):
            prior = read_json(resolve_path(config["reuse_journal"]))["archives"]
        for attack_name, attack in config["attacks"].items():
            if smoke and attack_name != "autoattack":
                continue
            for variant in config["variants"]:
                for name in config["models"]:
                    token = f"{variant}/{name}/{attack_name}"
                    attack_config = {
                        "dataset_root": study[f"{variant}_root"], "split": "test",
                        "checkpoints": {name: checkpoints[f"{variant}/{name}"]},
                        "attacks": [attack], "epsilon_pixels": config["epsilon_pixels"],
                        "seed": config["seed"], "device": config["device"],
                        "cpu_threads": config["cpu_threads"],
                        "batch_size": (config["autoattack_batch_sizes"][name] if attack_name == "autoattack"
                                       else config["batch_sizes"][name]),
                        "output_root": str(cache / ("smoke" if smoke else "full") / token),
                    }
                    if smoke:
                        attack_config["limit"] = attack_config["batch_size"]
                    if token not in journal["archives"] and token in prior:
                        previous = resolve_path(prior[token])
                        if (load_config(previous / "config.yaml") == attack_config
                                and read_json(previous / "metadata.json")["status"] == "complete"):
                            journal["archives"][token] = str(previous)
                            write_json(journal_path, journal)
                    if token not in journal["archives"]:
                        available = shutil.disk_usage(cache).free
                        needed = (attack_config.get("limit", 2425) * 128 * 128 * 4
                                  * len(config["epsilon_pixels"]))
                        if available < needed + 1024**3:
                            raise OSError(f"Not enough disk space for {token}")
                        directory = create_run(attack_config, "mstar-render-attacks")
                        journal["archives"][token] = str(directory)
                        write_json(journal_path, journal)
                    directory = resolve_path(journal["archives"][token])
                    metadata = read_json(directory / "metadata.json")
                    if metadata["status"] == "complete":
                        print(f"复用已完成档案 {token}", flush=True)
                        continue
                    print(f"生成 {token}，日志 {directory / 'generation.log'}", flush=True)
                    with (directory / "generation.log").open("a", encoding="utf-8") as stream:
                        result = subprocess.run(
                            [sys.executable, "-u", str(generator),
                             "--config", str(directory / "config.yaml"), "--resume", str(directory)],
                            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                        )
                    if result.returncode:
                        journal.update(status="failed", failed_group=token)
                        write_json(journal_path, journal)
                        raise RuntimeError(f"Attack generation failed for {token}; see {directory / 'generation.log'}")
                    print(f"完成 {token}", flush=True)
            # Score the inexpensive conditions before beginning AutoAttack.
            if not smoke and (config.get("evaluation_after_each_attack", True)
                              or attack_name == list(config["attacks"])[-1]):
                current = copy.deepcopy(study)
                current["evaluation"]["archives"] = {
                    variant: {
                        name: [path for token, path in journal["archives"].items()
                               if token.startswith(f"{variant}/{name}/")]
                        for name in config["models"]
                    }
                    for variant in config["variants"]
                }
                print(f"评价已完成的条件，当前完成至 {attack_name}", flush=True)
                evaluate_all(
                    current, trained, output,
                    resolve_path(study["sqrt_root"]), resolve_path(study["linear_root"]),
                )
                write_json(output / "attack_evaluation_config.json", current)
                print(f"结果表 {render_report(output)}", flush=True)
        if not smoke and config.get("postprocess"):
            subprocess.run(
                [sys.executable, "-u", str(resolve_path(config["postprocess"])),
                 "--journal", str(journal_path)],
                cwd=ROOT, check=True,
            )
        journal.update(status="complete")
        journal.pop("failed_group", None)
        write_json(journal_path, journal)
        print(f"全部完成 {journal_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/mstar_linear_attack_completion.yaml")
    parser.add_argument("--smoke", action="store_true", help="Time one AutoAttack batch per classifier and budget.")
    args = parser.parse_args()
    run(load_config(args.config), args.smoke)


if __name__ == "__main__":
    main()
