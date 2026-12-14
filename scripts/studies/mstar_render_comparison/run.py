"""Run the single-seed MSTAR linear versus square-root comparison."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml
from filelock import FileLock
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import stratified_partition
from advdetect.datasets.mstar import validate_mstar_dataset
from advdetect.datasets.mstar_display import LINEAR
from advdetect.utils.artifacts import sha256_file, stable_hash
from advdetect.utils.config import load_config, merge, resolve_path
from scripts.training.mstar.convert_mstar_raw import Chip, convert_chip


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def checked_path(root, relative):
    path = (root / relative).resolve()
    path.relative_to(root)
    return path


def preflight(config):
    import torch

    source = resolve_path(config["raw_root"])
    sqrt = resolve_path(config["sqrt_root"])
    linear = resolve_path(config["linear_root"])
    baseline = validate_mstar_dataset(sqrt)
    if not source.is_dir() or not baseline or not baseline.get("records"):
        raise ValueError("原始目录或平方根版清单缺失")
    if source == linear or sqrt == linear or baseline["image_size"] != 128:
        raise ValueError("线性版必须使用独立目录，且与 v3 一样采用 128 像素")
    if baseline["gray_representation"] != "sqrt_amplitude" or baseline["display_bounds"][0] != 0:
        raise ValueError("对照清单的灰度映射或下限不符")
    if baseline["counts"] != {"train": 2334, "val": 413, "test": 2425}:
        raise ValueError("v3 的分组数量与计划不符")
    records = baseline["records"]
    if (Counter(row["model_split"] for row in records) != baseline["counts"]
            or len({row["output"] for row in records}) != len(records)
            or len({row["source"] for row in records}) != len(records)):
        raise ValueError("v3 清单的分组或文件身份有误")
    for row in records:
        if not (source / row["source"]).is_file() or not (sqrt / row["output"]).is_file():
            raise FileNotFoundError(row["source"])
    train_configs = {name: load_config(path) for name, path in config["models"].items()}
    for name, model_config in train_configs.items():
        if (model_config["model"]["architecture"] != f"torchvision_{name}"
                or model_config["dataset"]["image_size"] != baseline["image_size"]):
            raise ValueError(f"分类器配置不匹配 {name}")
    if (config["training_device"].startswith("cuda") or config["evaluation"]["device"].startswith("cuda")):
        if not torch.cuda.is_available():
            raise RuntimeError("配置需要 CUDA，当前 Python 无法使用 CUDA")
    return source, sqrt, linear, baseline, train_configs


def convert_linear(source, sqrt, linear, baseline, version):
    binding = {
        "dataset_version": version,
        "paired_sqrt_manifest_sha256": sha256_file(sqrt / "conversion_manifest.json"),
    }
    marker = linear / "DATASET_STATUS.json"
    linear.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(linear) + ".lock", timeout=0):
        if marker.is_file():
            state = read_json(marker)
            if any(state.get(key) != value for key, value in binding.items()):
                raise ValueError(f"线性数据目录的输入绑定已改变 {linear}")
            if state["status"] == "ready":
                manifest = validate_mstar_dataset(linear)
                for row in manifest["records"]:
                    if sha256_file(checked_path(linear, row["output"])) != row["png_sha256"]:
                        raise ValueError(f"线性 PNG 与清单不符 {row['output']}")
                print("复用已验证的线性数据", flush=True)
                return
        elif linear.exists() and any(linear.iterdir()):
            raise ValueError(f"线性数据目录已有未识别的文件 {linear}")
        linear.mkdir(parents=True, exist_ok=True)
        write_json(marker, {**binding, "status": "building"})
        bounds = baseline["display_bounds"]
        records = []
        for index, row in enumerate(baseline["records"], 1):
            output = checked_path(linear, row["output"])
            chip = Chip(
                checked_path(source, row["source"]), row["source_split"], row["class"],
                row["rows"], row["cols"], 0, row["depression_degrees"], row["target_type"],
                row["parent_scene"], row["target_serial"],
            )
            stats = convert_chip(chip, output, bounds, baseline["image_size"], LINEAR)
            if stats["source_sha256"] != row["source_sha256"]:
                raise ValueError(f"原始文件与 v3 清单不符 {row['source']}")
            records.append({**row, **stats})
            if index % 500 == 0 or index == len(baseline["records"]):
                print(f"转换已完成 {index}/{len(baseline['records'])}", flush=True)
        summary = {key: value for key, value in baseline.items() if key != "records"}
        summary.update(
            binding, raw_root=str(source), gray_representation=LINEAR,
            gray_mapping_config={**baseline["gray_mapping_config"], "representation": LINEAR},
            pixel_transform="clip(amplitude/A,0,1); same A, quantization and resize as paired v3",
            display_range_fit_scope="frozen from the paired v3 training split",
            converter_sha256=sha256_file(Path(__file__)),
            display_transform_sha256=sha256_file(ROOT / "src/advdetect/datasets/mstar_display.py"),
            decoder_sha256=sha256_file(ROOT / "src/advdetect/datasets/phoenix.py"),
        )
        manifest_path = linear / "conversion_manifest.json"
        write_json(manifest_path, {**summary, "records": records})
        write_json(linear / "dataset_summary.json", summary)
        write_json(marker, {**binding, "status": "ready", "conversion_manifest_sha256": sha256_file(manifest_path)})


def run_stage(directory, command, key, artifacts):
    directory.mkdir(parents=True, exist_ok=True)
    state_file = directory / "stage.json"
    if state_file.exists():
        old = read_json(state_file)
        if old["key"] != key:
            raise ValueError(f"此目录已有不同实验配置，请更换 output_root {directory}")
        if old["status"] == "complete":
            if all(sha256_file(directory / name) == digest for name, digest in old["artifacts"].items()):
                print(f"跳过已完成步骤 {directory.name}", flush=True)
                return
            raise ValueError(f"已归档产物与运行记录不符 {directory}")
    write_json(state_file, {"status": "running", "key": key})
    log = directory / "stage.log"
    print(f"开始 {directory.name}，日志 {log}", flush=True)
    try:
        with log.open("a", encoding="utf-8") as stream:
            env = {**os.environ, "PYTHONUTF8": "1"}
            subprocess.run([sys.executable, "-u", *map(str, command)], cwd=ROOT, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        verified = {name: sha256_file(directory / name) for name in artifacts}
    except BaseException:
        write_json(state_file, {"status": "failed", "key": key, "log": str(log)})
        raise
    write_json(state_file, {"status": "complete", "key": key, "artifacts": verified})


def summarize_classification(output, trained, classes):
    results = []
    for model, directories in trained.items():
        variants = {}
        for variant, directory in directories.items():
            with (directory / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
                variants[variant] = {r["path"]: (int(r["label"]), int(r["prediction"])) for r in csv.DictReader(stream)}
        sqrt, linear = variants["sqrt"], variants["linear"]
        if sqrt.keys() != linear.keys() or any(sqrt[path][0] != linear[path][0] for path in sqrt):
            raise ValueError("两组测试样本身份或标签不同")
        pairs = [(label, p == label, linear[path][1] == label) for path, (label, p) in sqrt.items()]
        for name, subset in [("ALL", pairs)] + [
            (name, [row for row in pairs if row[0] == index]) for index, name in enumerate(classes)
        ]:
            total = len(subset)
            sqrt_acc = sum(a for _, a, _ in subset) / total
            linear_acc = sum(b for _, _, b in subset) / total
            results.append(dict(model=model, class_name=name, n=total, sqrt_accuracy=sqrt_acc,
                                linear_accuracy=linear_acc, accuracy_delta_pp=100*(linear_acc - sqrt_acc),
                                sqrt_correct_linear_wrong=sum(a and not b for _, a, b in subset),
                                sqrt_wrong_linear_correct=sum(not a and b for _, a, b in subset)))
    write_csv(output / "classification.csv", results)


def run(config, through, paths):
    source, sqrt, linear, baseline, model_configs = paths
    output = resolve_path(config["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "pipeline.lock", timeout=0):
        write_json(output / "resolved_config.json", config)
        convert_linear(source, sqrt, linear, baseline, config["linear_version"])
        if through == "data":
            return
        detector_base = load_config(config["evaluation"]["base_config"])
        val_records = sorted((row for row in baseline["records"] if row["model_split"] == "val"),
                             key=lambda row: row["output"])
        labels = np.array([baseline["class_to_index"][row["class"]] for row in val_records])
        calibration, selection = stratified_partition(labels, detector_base["calibration_size"], config["seed"])
        validation_paths = [val_records[i]["output"].removeprefix("val/") for i in sorted(selection)]
        write_json(output / "validation_split.json", {
            "selection": validation_paths,
            "calibration": [val_records[i]["output"].removeprefix("val/") for i in sorted(calibration)],
        })
        trained = {}
        for name, base in model_configs.items():
            trained[name] = {}
            for variant, root in (("sqrt", sqrt), ("linear", linear)):
                directory = output / f"train_{name}_{variant}"
                directory.mkdir(exist_ok=True)
                model_config = merge(base, {"dataset": {"converted_root": str(root)}, "training": {
                    "seed": config["seed"], "shuffle_seed": config["seed"], "epochs": config["epochs"],
                    "device": config["training_device"], "evaluate_test": True, "validation_paths": validation_paths,
                }})
                model_config["dataset"]["dataset_version"] = validate_mstar_dataset(root)["dataset_version"]
                config_file = directory / "training.yaml"
                config_file.write_text(yaml.safe_dump(model_config, allow_unicode=True), encoding="utf-8")
                script = ROOT / "scripts/training/mstar/train_mstar_resnet18.py"
                key = stable_hash([model_config, sha256_file(root / "conversion_manifest.json"), sha256_file(script)])
                weights = f"mstar_{name}_{directory.name}_best.pt"
                run_stage(directory, [script, "--config", config_file, "--run-dir", directory], key,
                          [weights, "final_metrics.json", "test_predictions.csv"])
                trained[name][variant] = directory
        summarize_classification(output, trained, baseline["class_names"])
        if through == "train":
            return
        from scripts.studies.mstar_render_comparison.evaluate import evaluate_all

        evaluate_all(config, trained, output, sqrt, linear)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/mstar_linear_comparison.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--check", action="store_true", help="Check data and environment without creating output.")
    parser.add_argument("--through", choices=["data", "train", "all"], default="all")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    paths = preflight(config)
    if args.check:
        print(f"检查通过，样本数 {paths[3]['counts']}，种子 {config['seed']}，模型 {list(config['models'])}", flush=True)
        return
    run(config, args.through, paths)


if __name__ == "__main__":
    main()
