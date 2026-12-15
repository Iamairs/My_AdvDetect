"""Evaluate CW/DeepFool without refitting the frozen r037 detector or threshold."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "research/r036_mstar_aspect_subspace")]

from advdetect.attacks import build_attack
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path
from research.r037_aspect_adaptive.core import AspectDetector, Encoder, evaluate
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_equal(actual, expected, description):
    if actual != expected:
        raise ValueError(f"{description} differs from frozen experiment")


def atomic_pack(path, values, metadata):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)
    save_json(path.with_suffix(".json"), metadata | {"sha256": sha256_file(path)})


def load_pack(path, ids, token):
    if not path.is_file() or not path.with_suffix(".json").is_file():
        return None
    metadata = read(path.with_suffix(".json"))
    require_equal(metadata["binding_token"], token, "Attack cache binding")
    require_equal(sha256_file(path), metadata["sha256"], "Attack cache hash")
    with np.load(path, allow_pickle=False) as saved:
        result = {key: saved[key].copy() for key in saved.files}
    np.testing.assert_array_equal(result["ids"], ids)
    return result, metadata


def report(output, rows, status):
    if rows:
        temporary = output / "metrics.tmp"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output / "metrics.csv")
    lines = ["# 方位子空间检测：CW与DeepFool补充实验", "",
             f"状态：{status}。", "",
             "复用r037冻结的权重、训练参考库、PCA、原始方位角、500张正常校准图与1,925张评价图。"
             "小规模检查仅取评价集每类1张，不作为正式结果。阈值不因攻击方法改变。",
             "攻击只优化分类器，不使用检测分数。两种攻击均为无固定epsilon的L2攻击，"
             "不能当作4/255、8/255的Linf攻击直接比较。CW使用c=1、1000步、lr=0.01、kappa=0，"
             "沿用项目有限tanh坐标及正确竞争类实现，保留库的提前停止；未做c的二分搜索。"
             "DeepFool使用50步、overshoot=0.02。",
             "", "| 模型 | 攻击 | 图数 | 正常误报率 | 分类攻击成功率 | 联合绕过率 | 成功攻击检出率 | 全输出AUROC | 成功子集AUROC | 成功子集L2中位数 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value, percentage=False):
        return "—" if value is None else f"{100 * value:.2f}%" if percentage else f"{value:.4f}"
    for row in rows:
        fields = [fmt(row[key], True) for key in ("clean_fpr", "attack_success_rate_on_clean_correct",
                                                   "joint_success_rate_on_clean_correct", "tpr_on_successful_attacks")]
        fields += [fmt(row[key]) for key in ("auroc_all_generated", "auroc_successful_only", "l2_success_median")]
        lines.append(f"| {row['model']} | {row['attack']} | {row['num_samples']} | " + " | ".join(fields) + " |")
    lines += ["", "分母：分类攻击成功率和联合绕过率以原图分类正确数为分母；检出率以其中攻击后错分图数为分母。"
              "全输出AUROC使用所有正常评价图与所有攻击输出；成功子集AUROC仍使用全部正常图，只筛选攻击侧。"
              "另存auroc_paper_protocol（正常侧也只保留原图分类正确者），不要混淆三种口径。",
              "", "缓存逐批保留图像、原始索引、真实标签、预测标签、分数、L2与Linf扰动。"
              "记录配置、源文件和输入SHA-256以防误用旧缓存；可断点续跑。"
              "本数据池曾用于研究探索，此处是固定模型补充评价。"]
    (output / "实验记录.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def frozen_inputs(config, frozen, frozen_config, names):
    paths = {frozen / filename for filename in ("progress.json", "config.yaml", "split.json")}
    paths |= {Path(__file__), ROOT / "src/advdetect/attacks/standard/library.py",
              ROOT / "src/advdetect/evaluation/metrics.py", ROOT / "src/advdetect/models/mstar.py",
              ROOT / "research/r037_aspect_adaptive/core.py",
              ROOT / "research/r024_csrd_model_discovery/discover.py",
              ROOT / "scripts/studies/sar_benchmark/generate_standard_attacks.py"}
    for name in names:
        info = frozen_config["models"][name]
        binding_path = resolve_path(info["binding"])
        binding = read(binding_path)
        stage_config = resolve_path(info["benchmark"]) / binding["stage"] / "evaluation_config.json"
        stage = read(stage_config)
        paths |= {binding_path, stage_config, resolve_path(stage["checkpoint"]),
                  resolve_path(stage["dataset_root"]) / "conversion_manifest.json"}
        paths |= {frozen / name / filename for filename in (
            "head.pt", "normal_state.npz", "prepared.json", "thresholds.json")}
    return {str(path): sha256_file(path) for path in sorted(paths)}


def load_frozen(config, frozen, frozen_config, split, name):
    info = frozen_config["models"][name]
    binding = read(resolve_path(info["binding"]))
    stage = resolve_path(info["benchmark"]) / binding["stage"]
    origin = read(stage / "evaluation_config.json")
    root, classes, images, labels, samples = read_data({**origin, "split": "test"})
    require_equal([row["path"] for row in samples], split["test_paths"], "Test image ordering")
    require_equal(labels.tolist(), split["labels"], "Test labels")
    manifest_hash = sha256_file(root / "conversion_manifest.json")
    require_equal(manifest_hash, binding["dataset_sha256"], "Dataset manifest")
    require_equal(manifest_hash, split["dataset_manifest_sha256"], "Dataset split manifest")
    checkpoint = resolve_path(origin["checkpoint"])
    require_equal(sha256_file(checkpoint), binding["checkpoint_sha256"], "Classifier checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_classifier_dataset(payload, root)
    folder = frozen / name
    marker = read(folder / "prepared.json")
    require_equal(sha256_file(folder / "head.pt"), marker["head_sha256"], "Frozen head")
    require_equal(sha256_file(folder / "normal_state.npz"), marker["normal_sha256"], "Frozen normal state")
    model = MstarClassifier(payload).eval().requires_grad_(False).to(config["device"])
    encoder = Encoder(model, binding["taps"])
    detector = AspectDetector(encoder, torch.load(folder / "head.pt", map_location="cpu", weights_only=True))
    detector = detector.to(config["device"]).eval()
    with np.load(folder / "normal_state.npz", allow_pickle=False) as saved:
        normal = {key: saved[key].copy() for key in saved.files}
    calibration = read(folder / "thresholds.json")["calibration15"]
    current = calibrate_threshold(normal["scores"][split["calibration15_ids"]], frozen_config["target_fpr"])
    require_equal(current, calibration, "Normal threshold")
    # Check all original batches, including calibration images; never silently refit.
    predictions, scores = evaluate(detector, images, torch.from_numpy(normal["bins"]), config["score_batch_size"])
    np.testing.assert_array_equal(predictions, normal["predictions"])
    np.testing.assert_allclose(scores, normal["scores"], rtol=2e-5, atol=2e-6)
    return detector, images, labels, normal, calibration


def summarize(name, attack_config, ids, labels, normal, parts, metadata, calibration, token):
    values = {key: np.concatenate([part[key] for part in parts]) for key in (
        "ids", "labels", "predictions", "scores", "l2", "linf")}
    np.testing.assert_array_equal(values["ids"], ids)
    np.testing.assert_array_equal(values["labels"], labels[ids])
    successful = (normal["predictions"][ids] == labels[ids]) & (values["predictions"] != labels[ids])
    result = dict(model=name, attack=attack_config["name"], norm="L2", binding_token=token,
                  **detection_metrics(normal["scores"][ids], values["scores"], normal["predictions"][ids],
                                      values["predictions"], labels[ids], calibration))
    for key in ("l2", "linf"):
        for suffix, select in (("all", np.ones(len(ids), dtype=bool)), ("success", successful)):
            chosen = values[key][select]
            for statistic, q in (("median", .5), ("p95", .95), ("max", 1.)):
                result[f"{key}_{suffix}_{statistic}"] = float(np.quantile(chosen, q)) if len(chosen) else None
    result["attack_seconds"] = sum(item["attack_seconds"] for item in metadata)
    return result, values


def run(config, pilot=False, requested_models=None):
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    frozen = resolve_path(config["frozen_output_root"])
    require_equal(read(frozen / "progress.json")["status"], "complete", "Frozen experiment completion")
    frozen_config = load_config(frozen / "config.yaml")
    require_equal(config["score_batch_size"], frozen_config["capture_batch_size"], "Score batch size")
    split = read(frozen / "split.json")
    ids = np.asarray(split["evaluation_ids"], dtype=np.int64)
    labels = np.asarray(split["labels"])
    if pilot:
        ids = np.concatenate([ids[labels[ids] == cls][:config["pilot_per_class"]] for cls in np.unique(labels)])
    if set(ids.tolist()) & set(split["calibration15_ids"]):
        raise ValueError("Calibration/evaluation overlap")
    names = requested_models or list(config["models"])
    if set(names) - set(config["models"]):
        raise ValueError("Unknown requested model")
    output, cache = resolve_path(config["output_root"]), resolve_path(config["cache_root"])
    if pilot:
        output, cache = output / "pilot", cache / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    # Bind the complete configured model set so a --models subset can be resumed later.
    binding = {"config": config, "pilot": pilot, "ids": ids.tolist(),
               "files": frozen_inputs(config, frozen, frozen_config, list(config["models"])),
               "versions": {key: importlib.metadata.version(key) for key in ("torch", "torchattacks", "timm")}}
    token = stable_hash(binding)
    with FileLock(output / "run.lock", timeout=0):
        binding_path = output / "binding.json"
        if binding_path.is_file():
            require_equal(read(binding_path), binding, "Run identity; use a new output root after changes")
        else:
            save_json(binding_path, binding)
        (output / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        state_file = output / "progress.json"
        state = read(state_file) if state_file.is_file() else {"started_at": datetime.now().isoformat()}
        state.update(status="running", binding_token=token, evaluation_n=len(ids))
        save_json(state_file, state)
        metrics_path = output / "metrics.json"
        rows = read(metrics_path) if metrics_path.is_file() else []
        report(output, rows, "小规模检查运行中" if pilot else "运行中")
        try:
            for name in names:
                print(f"PREPARE {name} n={len(ids)} pilot={pilot}", flush=True)
                detector, images, truth, normal, calibration = load_frozen(config, frozen, frozen_config, split, name)
                require_equal(truth.tolist(), labels.tolist(), "Loaded evaluation labels")
                batch_size = config["models"][name]["batch_size"]
                for attack_config in config["attacks"]:
                    method = attack_config["name"]
                    folder = cache / name / method
                    folder.mkdir(parents=True, exist_ok=True)
                    attack = build_attack(detector.encoder.model, attack_config)
                    parts, timings = [], []
                    for start in range(0, len(ids), batch_size):
                        chosen = ids[start:start + batch_size]
                        path = folder / f"batch_{start:05d}.npz"
                        saved = load_pack(path, chosen, token)
                        if saved is None:
                            seed_everything(config["seed"] + start)
                            x, y = images[chosen].to(config["device"]), truth[chosen].to(config["device"])
                            print(f"ATTACK {name} {method} {start}/{len(ids)}", flush=True)
                            if x.is_cuda:
                                torch.cuda.synchronize()
                            started = time.perf_counter()
                            with torch.enable_grad():
                                adversarial = attack(x, y).detach()
                            if adversarial.is_cuda:
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter() - started
                            if not torch.isfinite(adversarial).all() or adversarial.min() < 0 or adversarial.max() > 1:
                                raise ValueError("Invalid attack output")
                            delta = (adversarial - x).flatten(1)
                            values = {"images": adversarial.cpu().numpy(), "ids": chosen,
                                      "labels": y.cpu().numpy(), "l2": delta.norm(p=2, dim=1).cpu().numpy(),
                                      "linf": delta.abs().amax(1).cpu().numpy()}
                            # Scores are recomputed below with fixed score batches, separate from attack batches.
                            atomic_pack(path, values, {"binding_token": token, "attack_seconds": elapsed,
                                                       "model": name, "attack_config": attack_config})
                            saved = load_pack(path, chosen, token)
                        values, metadata = saved
                        if not np.isfinite(values["images"]).all() or values["images"].min() < 0 or values["images"].max() > 1:
                            raise ValueError("Invalid cached image range")
                        parts.append(values)
                        timings.append(metadata)
                        state.update(model=name, attack=method, completed_samples=start + len(chosen))
                        save_json(state_file, state)
                    # Match deployment scoring geometry independently of attack batch size.
                    all_images = torch.from_numpy(np.concatenate([part["images"] for part in parts]))
                    predicted, scores = evaluate(detector, all_images, torch.from_numpy(normal["bins"][ids]),
                                                 config["score_batch_size"])
                    offset = 0
                    for part in parts:
                        count = len(part["ids"])
                        part["predictions"], part["scores"] = predicted[offset:offset + count], scores[offset:offset + count]
                        offset += count
                    row, values = summarize(name, attack_config, ids, labels, normal, parts, timings, calibration, token)
                    model_output = output / name
                    model_output.mkdir(exist_ok=True)
                    atomic_pack(model_output / f"{method}_scores.npz", values,
                                {"binding_token": token, "attack_seconds": row["attack_seconds"]})
                    rows = [r for r in rows if (r["model"], r["attack"]) != (name, method)] + [row]
                    save_json(metrics_path, rows)
                    report(output, rows, "小规模检查阶段结果" if pilot else "阶段结果")
                    print(f"RESULT {name} {method} ASR={row['attack_success_rate_on_clean_correct']} "
                          f"TPR={row['tpr_on_successful_attacks']} AUROC={row['auroc_all_generated']} "
                          f"attack_seconds={row['attack_seconds']:.1f}", flush=True)
                    del all_images, parts, attack
                del detector, images
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            complete = len(rows) == len(config["models"]) * len(config["attacks"])
            state.update(status="complete" if complete else "partial", finished_at=datetime.now().isoformat())
            save_json(state_file, state)
            report(output, rows, ("小规模流程检查完成，不是正式结果" if pilot else "全部完成") if complete else "部分模型完成")
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            save_json(state_file, state)
            report(output, rows, f"失败：{error!r}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/aspect_cw_deepfool.yaml")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    run(load_config(args.config), args.pilot, args.models)
