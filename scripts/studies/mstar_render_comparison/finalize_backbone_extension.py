"""Score the fixed aspect method and merge the four linear-rendering backbones."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "research/r036_mstar_aspect_subspace")]

import replay_linear as aspect
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.artifacts import sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mstar_render_comparison.evaluate import clean_metrics
from scripts.studies.mstar_render_comparison.report import render_report
from scripts.studies.mstar_render_comparison.run import read_json, write_csv, write_json


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(path, [{key: row.get(key, "") for key in columns} for row in rows])


def completed_stage(output, model, methods):
    candidates = []
    for directory in output.glob(f"detect_{model}_linear_*"):
        config = read_json(directory / "evaluation_config.json")
        if (set(config["methods"]) == set(methods) and len(config["archives"]) == 3
                and read_json(directory / "stage.json")["status"] == "complete"):
            candidates.append(directory)
    if len(candidates) != 1:
        raise ValueError(f"Expected one frozen full evaluation stage for {model}: {candidates}")
    return candidates[0]


def old_aspect_clean(config):
    directory = resolve_path(config["baseline_aspect_root"])
    benchmark = resolve_path(config["baseline_clean"]).parent
    classes = read_json(ROOT / "data/mstar_soc_linear_v1/conversion_manifest.json")["class_names"]
    rows = []
    for model in ("resnet18", "vgg19"):
        binding = read_json(directory / f"{model}_binding.json")
        with np.load(benchmark / binding["stage"] / "clean_scores.npz") as source:
            labels = source["labels"]
        with np.load(directory / f"{model}_scores.npz") as source:
            cal = {name: source[f"cal_{name}"] for name in ("Aspect-Subspace", "Aspect-Distance")}
            clean = {name: source[f"normal_{name}"] for name in cal}
        thresholds = {name: calibrate_threshold(values, .05) for name, values in cal.items()}
        rows.extend(dict(backbone=model, variant="linear", **row)
                    for row in clean_metrics(classes, labels, cal, clean, thresholds))
    return rows


def audit_archives(journal, output, trained_root):
    checks = []
    for token, folder in journal["archives"].items():
        variant, model, attack = token.split("/")
        folder = Path(folder)
        assert read_json(folder / "metadata.json")["status"] == "complete"
        expected = read_csv(trained_root / f"train_{model}_{variant}" / "test_predictions.csv")
        labels = np.array([int(row["label"]) for row in expected])
        predictions = np.array([int(row["prediction"]) for row in expected])
        for group in read_json(folder / "summary.json"):
            condition = f"{attack}_{group['epsilon_pixels']}_255"
            path = folder / model / condition
            assert group["checkpoint_sha256"] == journal["binding"]["checkpoint_sha256"][f"{variant}/{model}"]
            assert sha256_file(path / "adv_images.npy") == group["adv_sha256"]
            assert sha256_file(path / "scores.npz") == group["scores_sha256"]
            if attack == "autoattack":
                assert group["attack"]["steps"] == 100
            images = np.load(path / "adv_images.npy", mmap_mode="r", allow_pickle=False)
            assert images.shape == (2425, 1, 128, 128) and images.dtype == np.float32
            with np.load(path / "scores.npz", allow_pickle=False) as scores:
                np.testing.assert_array_equal(scores["labels"], labels)
                np.testing.assert_array_equal(scores["sample_ids"], np.arange(2425))
                np.testing.assert_array_equal(scores["clean_predictions"], predictions)
                np.testing.assert_array_equal(scores["attack_success"],
                                              (predictions == labels) & (scores["adv_predictions"] != labels))
                assert scores["linf"].max() <= group["attack"]["epsilon"] + 1e-6
            for start in range(0, len(images), 128):
                batch = np.asarray(images[start:start + 128])
                assert np.isfinite(batch).all() and batch.min() >= 0 and batch.max() <= 1
            checks.append(dict(model=model, condition=condition, n=2425,
                               directory=str(path), adv_sha256=group["adv_sha256"]))
    assert len(checks) == 12
    write_json(output / "completion_audit.json", {
        "status": "verified", "conditions": 12, "attack_outputs": 29100,
        "baseline_metrics": 96, "aspect_metrics": 24, "archives": checks,
    })


def run(journal_path):
    journal = read_json(journal_path)
    config = journal["binding"]["config"]
    assert sha256_file(Path(__file__)) == journal["binding"]["postprocess_sha256"]
    for relative, digest in journal["binding"]["postprocess_sources_sha256"].items():
        assert sha256_file(ROOT / relative) == digest
    for relative, digest in journal["binding"]["baseline_sha256"].items():
        assert sha256_file(resolve_path(relative)) == digest
    study = load_config(config["study_config"])
    output = resolve_path(study["output_root"])
    trained_root = resolve_path(config["trained_root"])
    aspect.CFG.clear()
    aspect.CFG.update(journal["binding"]["aspect_config_snapshot"])
    aspect.SETTINGS = aspect.CFG["linear_replay"]
    base = read_csv(output / "offline_detection.csv")
    base = [row for row in base if row["method"] in study["evaluation"]["methods"]]
    assert len(base) == 96 and all(row["status"] == "complete" for row in base)
    extra, clean = [], read_csv(output / "clean_detection.csv")
    destination = output / "aspect_completion"
    destination.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=2):
        for model in config["models"]:
            stage = completed_stage(output, model, study["evaluation"]["methods"])
            selection = pd.DataFrame([row for row in base if row["backbone"] == model])
            selection[["num_successful_attacks", "num_clean_correct"]] = selection[
                ["num_successful_attacks", "num_clean_correct"]].astype(int)
            extra.extend(aspect.run(
                model, {"stage": stage.name, "taps": config["aspect_taps"][model]},
                selection, torch.device(config["device"]), benchmark=output, destination=destination,
            ))
            previous = trained_root / f"clean_{model}_linear"
            with np.load(previous / "aspect_scores.npz") as frozen, np.load(
                destination / f"{model}_scores.npz"
            ) as current:
                for method in ("Aspect-Subspace", "Aspect-Distance"):
                    np.testing.assert_allclose(current[f"normal_{method}"], frozen[method], rtol=1e-7, atol=1e-8)
            clean.extend(dict(backbone=model, variant="linear", **row)
                         for row in read_csv(previous / "正常误报.csv")
                         if row["method"] in {"Aspect-Subspace", "Aspect-Distance"})
    combined = base + extra
    assert len(combined) == 120
    table(output / "offline_detection.csv", combined)
    table(output / "completed_detection.csv", combined)
    table(output / "clean_detection.csv", clean)
    render_report(output)
    baseline = read_csv(resolve_path(config["baseline_results"]))
    assert len(baseline) == 120 and all(row["variant"] == "linear" for row in baseline)
    all_rows = baseline + combined
    assert len({(r["backbone"], r["condition"], r["method"]) for r in all_rows}) == 240
    together = output / "all_linear_models"
    together.mkdir(exist_ok=True)
    table(together / "offline_detection.csv", all_rows)
    table(together / "completed_detection.csv", all_rows)
    previous_clean = [row for row in read_csv(resolve_path(config["baseline_clean"]))
                      if row["variant"] == "linear"]
    table(together / "clean_detection.csv", previous_clean + old_aspect_clean(config) + clean)
    render_report(together)
    audit_archives(journal, output, trained_root)
    records = ["# MobileNetV1 与 ViT-Tiny 线性版攻击及检测实验", "",
               "完成两种分类器的 12 个攻击条件，共 29,100 张输出。配置、划分和阈值口径沿用此前线性版对照。",
               "八种基线共 96 条评价，方位子空间与方位距离共 24 条。方位方法使用原始 Phoenix 头部的 TargetAz。",
               "独立校准来自 17°，正式测试来自 15°。测试 ROC 工作点作为描述性同误报对照。",
               "", "[完整两模型结果](对抗检测对比.md) · [四分类器合并结果](all_linear_models/对抗检测对比.md)",
               "", "方位参数与层位按已完成正常误报评价时的配置固定，新的正常分数与旧记录一致。",
               "本轮沿用项目 MSTAR 适配与单种子协议，DoFA 搜索种群 8、迭代 3、遮挡子样本上限 16。"]
    (output / "实验记录.md").write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"扩展实验与四模型汇总完成 {together}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True)
    run(Path(parser.parse_args().journal))
