"""Evaluate normal SAR samples with frozen clean-calibrated detectors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from replay_linear import (
    MstarClassifier,
    Point,
    Reference,
    ROOT,
    CFG,
    capture_part,
    metadata,
    pca_coordinates,
    read,
    read_data,
    save,
    sha256_file,
    validate_classifier_dataset,
)
from scripts.studies.mstar_render_comparison.evaluate import (
    calibrate_threshold,
    clean_metrics,
    evaluate,
)

SETTINGS = CFG["linear_clean_extension"]
DEST = ROOT / SETTINGS["output_dir"]


def aspect_normal(config, stage, layer_names, device):
    root, classes, train, train_labels, train_rows = read_data(
        {**config, "split": "train"}
    )
    _, cal_classes, val, _, val_rows = read_data({**config, "split": "val"})
    _, test_classes, test, test_labels, test_rows = read_data(
        {**config, "split": "test"}
    )
    assert classes == cal_classes == test_classes
    cal_rows = read(stage / "split.json")["calibration"]
    indices = [row["id"] for row in cal_rows]
    assert [val_rows[i] for i in indices] == cal_rows
    angles = metadata(root, {"train": train_rows, "cal": cal_rows, "normal": test_rows})
    checkpoint = Path(config["checkpoint"])
    params = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_classifier_dataset(params, root)
    runner = MstarClassifier(params).to(device).eval().requires_grad_(False)
    taps = [Point(name, "fixed") for name in layer_names]
    vectors, predictions = {}, {}
    for role, images in [("train", train), ("cal", val[indices]), ("normal", test)]:
        predictions[role], layers = capture_part(runner, taps, images, device)
        vectors.update({f"{role}_{i}": values for i, values in enumerate(layers)})
    with np.load(stage / "clean_scores.npz") as archived:
        np.testing.assert_array_equal(archived["predictions"], predictions["normal"])
    with threadpool_limits(limits=2):
        projected = pca_coordinates(
            vectors, np.arange(len(train_labels)), roles=["cal", "normal"]
        )
        bank = Reference(projected["train"], train_labels.numpy(), angles["train"])
        scores = {}
        for role in ("cal", "normal"):
            v = bank.projection(
                projected[role], predictions[role], angles[role], "angle"
            )
            scores[role] = {"Aspect-Subspace": v[:, 2], "Aspect-Distance": v[:, 0]}
        bank.neighborhood.cache_clear()
    thresholds = {
        key: calibrate_threshold(value, config["target_fpr"])
        for key, value in scores["cal"].items()
    }
    save(stage / "aspect_thresholds.json", thresholds)
    save(
        stage / "binding.json",
        dict(
            checkpoint_sha256=sha256_file(checkpoint),
            dataset_sha256=sha256_file(root / "conversion_manifest.json"),
            taps=layer_names,
        ),
    )
    np.savez_compressed(
        stage / "aspect_scores.npz", labels=test_labels.numpy(), **scores["normal"]
    )
    rows = clean_metrics(
        classes, test_labels.numpy(), scores["cal"], scores["normal"], thresholds
    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(SETTINGS["taps"]))
    args = parser.parse_args()
    benchmark = ROOT / SETTINGS["benchmark"]
    config = read(benchmark / SETTINGS["template_stage"] / "evaluation_config.json")
    save(DEST / "validation_split.json", read(benchmark / "validation_split.json"))
    summary = []
    for name in args.models:
        trained = DEST / f"train_{name}_linear"
        final = read(trained / "final_metrics.json")
        stage = DEST / f"clean_{name}_linear"
        stage.mkdir(exist_ok=True)
        selected = dict(
            config,
            model=name,
            methods=SETTINGS["methods"],
            conditions=[],
            dataset_root=SETTINGS["dataset_root"],
            checkpoint=final["checkpoint"],
            archives=[],
        )
        save(stage / "evaluation_config.json", selected)
        evaluate(selected, stage)
        aspect = aspect_normal(
            selected, stage, SETTINGS["taps"][name], torch.device(config["device"])
        )
        clean = pd.concat([pd.read_csv(stage / "clean.csv"), aspect], ignore_index=True)
        clean.to_csv(stage / "正常误报.csv", index=False, encoding="utf-8-sig")
        overall = clean[clean.class_name == "ALL"].copy()
        overall["model"] = name
        overall["best_epoch"] = final["best_epoch"]
        overall["test_accuracy"] = final["test"]["accuracy"]
        summary.append(overall)
        print(
            overall[["method", "calibration_fpr", "test_fpr"]].to_string(index=False),
            flush=True,
        )
    merged = pd.concat(summary, ignore_index=True)
    merged.to_csv(DEST / "正常误报汇总.csv", index=False, encoding="utf-8-sig")
    columns = [
        "model",
        "method",
        "best_epoch",
        "test_accuracy",
        "calibration_fpr",
        "test_fpr",
    ]
    header = [
        "# MSTAR 线性灰度分类器扩展",
        "",
        "沿用 128×128 单通道输入和线性基准的训练、开发、正常校准和测试划分。分类器训练 60 轮，用开发集选权重。普通检测器用正常训练图拟合，再用相同的 200 张 17° 正常图按 5% 误报校准。",
        "",
        "下表汇总干净分类准确率和正常误报率。测试误报来自官方 15° 正常图。",
        "",
        "| 模型 | 方法 | 最佳轮 | 测试准确率 | 校准误报率 | 测试误报率 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model, method, epoch, acc, cal_fpr, test_fpr in merged[columns].itertuples(
        index=False, name=None
    ):
        header.append(
            f"| {model} | {method} | {epoch} | {acc:.2%} | {cal_fpr:.2%} | {test_fpr:.2%} |"
        )
    (DEST / "实验记录.md").write_text("\n".join(header) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
