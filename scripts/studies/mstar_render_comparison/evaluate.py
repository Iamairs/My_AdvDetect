"""Score clean inputs and verified offline archives for the MSTAR rendering study."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import stratified_partition
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import choose_device, sha256_file, stable_hash, seed_everything
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.comparison import FeatureView
from scripts.studies.sar_benchmark.evaluate_detectors import empirical_tpr, fit_detectors, read_data, score
from scripts.studies.mstar_render_comparison.run import read_json, run_stage, write_csv, write_json

CLEAN_FIT_METHODS = {"CSRD", "FS", "MD", "LR", "MSP", "ED"}
SUPERVISED_FIT_METHODS = {"LID", "DoFA"}


def find_archived_group(config, token, dataset_hash, checkpoint_hash, classes, entries):
    name, budget, _ = token.split("_")
    paths = config["archives"]
    last_error = "未配置匹配的离线档案"
    for archive in map(resolve_path, paths):
        if not (archive / "metadata.json").is_file():
            last_error = "离线档案不存在"
            continue
        if read_json(archive / "metadata.json")["status"] != "complete":
            last_error = "离线档案尚未完成"
            continue
        inputs = read_json(archive / "inputs.json")
        if (inputs["split"] != "test" or inputs["conversion_manifest_sha256"] != dataset_hash
                or inputs["class_names"] != classes or inputs["samples"] != entries):
            last_error = "离线档案的图像版本或样本身份不匹配"
            continue
        for row in read_json(archive / "summary.json"):
            if (row["model"], row["attack"]["name"], str(row["epsilon_pixels"])) != (config["model"], name, budget):
                continue
            if row["checkpoint_sha256"] != checkpoint_hash:
                last_error = "离线档案的分类器权重不匹配"
                continue
            folder = archive / config["model"] / token
            filename = folder / "adv_images.npy"
            scores = folder / "scores.npz"
            if sha256_file(filename) != row["adv_sha256"] or sha256_file(scores) != row["scores_sha256"]:
                raise ValueError(f"离线档案的文件校验失败 {folder}")
            return (filename, scores), ""
    return None, last_error


def clean_metrics(classes, labels, val_scores, test_scores, calibrations):
    rows = []
    for method, test in test_scores.items():
        calibration = calibrations[method]
        threshold = calibration["threshold"]
        cutoff = float("inf") if threshold is None else threshold
        for class_name, mask in [("ALL", np.ones(len(labels), dtype=bool))] + [
            (name, labels == index) for index, name in enumerate(classes)
        ]:
            scores = test[mask]
            rows.append(dict(method=method, class_name=class_name, n=len(scores), threshold=threshold,
                             calibration_n=len(val_scores[method]), calibration_fpr=calibration["empirical_calibration_fpr"],
                             false_positives=int((scores > cutoff).sum()), test_fpr=float((scores > cutoff).mean()),
                             clean_median=float(np.median(scores)), clean_p95=float(np.quantile(scores, .95))))
    return rows


def evaluate(config, output):
    methods = config["methods"]
    if not methods or not set(methods) <= CLEAN_FIT_METHODS | SUPERVISED_FIT_METHODS:
        raise ValueError("检测器名称不受此评价入口支持")
    torch.set_num_threads(config["cpu_threads"])
    device = choose_device(config["device"])
    seed = config["seed"]
    seed_everything(seed)
    root, classes, test, test_labels, entries = read_data({**config, "split": "test"})
    _, train_classes, train, train_labels, train_entries = read_data({**config, "split": "train"})
    _, val_classes, val, val_labels, val_entries = read_data({**config, "split": "val"})
    if classes != train_classes or classes != val_classes:
        raise ValueError("分类标签顺序不一致")
    calibration, selection = (sorted(ids) for ids in stratified_partition(
        val_labels.numpy(), config["calibration_size"], seed))
    expected = read_json(output.parent / "validation_split.json")
    for name, ids in (("calibration", calibration), ("selection", selection)):
        if [val_entries[i]["path"].removeprefix("val/") for i in ids] != expected[name]:
            raise ValueError(f"训练和检测的验证集划分不同 {name}")
    write_json(output / "split.json", {name: [val_entries[i] for i in ids]
                                      for name, ids in [("calibration", calibration), ("selection", selection)]})
    checkpoint = resolve_path(config["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_classifier_dataset(payload, root)
    model = MstarClassifier(payload).to(device).eval().requires_grad_(False)
    if model.classes != classes:
        raise ValueError("权重中的类别顺序与数据不一致")
    view = FeatureView(model, config["features"][config["model"]]).eval()
    fitted = fit_detectors(view, (train.to(device), train_labels, val[selection].to(device), val_labels[selection]),
                           config, output)
    if set(methods) & SUPERVISED_FIT_METHODS:
        state = torch.load(output / "detectors.pt", map_location="cpu", weights_only=True)
        fit_ids = state["supervised_fit_ids"].tolist()
        used = {
            "fit_attack": load_config(config["supervised_fit_attack"])["attack"],
            "fit_requested": config["supervised_fit_size"],
            "fit_successful_pairs": [train_entries[i] for i in fit_ids],
            "calibration": [val_entries[i] for i in calibration],
        }
        if "LID" in state:
            used["lid_references"] = [train_entries[i] for i in state["LID"]["reference_ids"].tolist()]
        if "DoFA" in state:
            positions = state["DoFA"]["selection_positions"].tolist()
            used["selection_successful_pairs"] = [val_entries[selection[i]] for i in positions]
        write_json(output / "supervised_split.json", used)
    _, val_scores = score(view, val[calibration].to(device), fitted, config)
    clean_pred, clean_scores = score(view, test.to(device), fitted, config)
    labels = test_labels.numpy()
    thresholds = {method: calibrate_threshold(values, config["target_fpr"]) for method, values in val_scores.items()}
    write_json(output / "thresholds.json", thresholds)
    write_csv(output / "clean.csv", clean_metrics(classes, labels, val_scores, clean_scores, thresholds))
    np.savez_compressed(output / "clean_scores.npz", labels=labels, predictions=clean_pred, **clean_scores)
    if set(methods) & SUPERVISED_FIT_METHODS:
        np.savez_compressed(output / "calibration_scores.npz", labels=val_labels[calibration].numpy(), **val_scores)

    dataset_hash = sha256_file(root / "conversion_manifest.json")
    checkpoint_hash = sha256_file(checkpoint)
    rows = []
    for token in config["conditions"]:
        group, reason = find_archived_group(config, token, dataset_hash, checkpoint_hash, classes, entries)
        if group is None:
            rows.extend(dict(condition=token, method=method, status="pending", reason=reason) for method in methods)
            continue
        filename, score_file = group
        print(f"读取固定样本 {token}，{filename}", flush=True)
        with np.load(score_file, allow_pickle=False) as history:
            np.testing.assert_array_equal(history["labels"], labels)
            np.testing.assert_array_equal(history["sample_ids"], np.arange(len(labels)))
        images = np.load(filename, allow_pickle=False)
        if (images.shape != tuple(test.shape) or images.dtype != np.float32 or not np.isfinite(images).all()
                or images.min() < 0 or images.max() > 1):
            raise ValueError(f"离线输入的尺寸、类型或范围不符 {filename}")
        pred, scores = score(view, torch.from_numpy(images).to(device), fitted, config)
        np.savez_compressed(output / f"{token}_scores.npz", predictions=pred, **scores)
        del images
        for method in methods:
            metrics = detection_metrics(clean_scores[method], scores[method], clean_pred, pred, labels, thresholds[method])
            cutoff = thresholds[method]["threshold"]
            correct = clean_pred == labels
            success = correct & (pred != labels)
            rows.append(dict(condition=token, method=method, status="complete", reason="",
                             tpr_all=float((scores[method] > cutoff).mean()) if cutoff is not None else 0.0,
                             tpr_at_empirical_test_fpr=empirical_tpr(
                                 clean_scores[method][correct], scores[method][success], config["target_fpr"]
                             ) if success.any() else None,
                             **metrics))
    for token in config["conditions"]:
        rows.extend(dict(condition=token, method=method, status="pending", reason="需要相同版本独立拟合的检测器")
                    for method in ("LID", "DoFA") if method not in methods)
    write_json(output / "evaluation.json", rows)


def archive_identity(paths):
    return [
        {filename: sha256_file(directory / filename)
         for filename in ("inputs.json", "summary.json", "metadata.json") if (directory / filename).is_file()}
        for directory in map(resolve_path, paths)
    ]


def evaluate_all(config, trained, output, sqrt, linear, summary_prefix=""):
    settings = config["evaluation"]
    base = load_config(settings["base_config"])
    clean_rows, evaluations = [], []
    for backbone, variants in trained.items():
        for variant, training_dir in variants.items():
            weights = read_json(training_dir / "final_metrics.json")["checkpoint"]
            archives = settings["archives"].get(variant, {}).get(backbone, [])
            # Pass only the settings used by the offline benchmark.
            model_config = {key: base[key] for key in
                            ("cpu_threads", "target_fpr", "calibration_size", "features", "csrd", "fs", "md", "lr")}
            supervised = set(settings["methods"]) & SUPERVISED_FIT_METHODS
            if supervised:
                model_config.update({key: base[key] for key in (
                    "supervised_fit_size", "supervised_selection_size", "supervised_fit_attack", "lid", "dofa",
                )})
                model_config["supervised_implementation_sha256"] = {
                    relative: sha256_file(ROOT / relative) for relative in (
                        "scripts/studies/sar_benchmark/evaluate_detectors.py",
                        "research/r015_sar_benchmark/dofa.py",
                        "research/r015_sar_benchmark/dofa_selection.py",
                        "src/advdetect/detectors/baselines/sar.py",
                        "src/advdetect/attacks/standard/library.py",
                    )
                }
                model_config["fit_attack_config"] = load_config(model_config["supervised_fit_attack"])["attack"]
            model_config.update(model=backbone, variant=variant, checkpoint=weights, seed=config["seed"],
                                dataset_root=str(sqrt if variant == "sqrt" else linear), archives=archives)
            model_config.update({key: settings[key] for key in ("device", "methods", "batch_size", "conditions")})
            model_config["lr"]["hidden_dim"] = settings["lr_hidden_dim"]
            key = stable_hash([model_config, sha256_file(resolve_path(weights)), archive_identity(archives),
                               sha256_file(Path(__file__))])
            directory = output / f"detect_{backbone}_{variant}_{key[:8]}"
            directory.mkdir(exist_ok=True)
            config_path = directory / "evaluation_config.json"
            write_json(config_path, model_config)
            artifacts = ["clean.csv", "clean_scores.npz", "evaluation.json", "thresholds.json"]
            if supervised:
                artifacts += ["detectors.pt", "supervised_split.json", "calibration_scores.npz"]
                artifacts += [f"{token}_scores.npz" for token in model_config["conditions"]]
            if "DoFA" in settings["methods"]:
                artifacts.append("dofa_search.json")
            run_stage(directory, [Path(__file__), config_path], key, artifacts)
            with (directory / "clean.csv").open(encoding="utf-8", newline="") as stream:
                clean_rows.extend(dict(backbone=backbone, variant=variant, **row) for row in csv.DictReader(stream))
            evaluations.extend(dict(backbone=backbone, variant=variant, **row)
                               for row in read_json(directory / "evaluation.json"))
    write_csv(output / f"{summary_prefix}clean_detection.csv", clean_rows)
    keys = list(dict.fromkeys(key for row in evaluations for key in row))
    write_csv(output / f"{summary_prefix}offline_detection.csv", [{key: row.get(key, "") for key in keys} for row in evaluations])


if __name__ == "__main__":
    path = Path(sys.argv[1])
    evaluate(json.loads(path.read_text(encoding="utf-8")), path.parent)
