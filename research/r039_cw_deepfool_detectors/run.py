"""Compare frozen detectors on the completed, identity-verified r038 attacks."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "research/r036_mstar_aspect_subspace")]

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.detectors.baselines.lr import upstream
from advdetect.detectors.baselines.sar import LIDDetector, MahalanobisDetector, linear_score
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models.mstar import MstarClassifier
from advdetect.optimization.simplex import FixedSimplexQP
from advdetect.utils.artifacts import save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.comparison import FeatureView, SharedReferenceScore, lid_vectors
from research.r015_sar_benchmark.dofa import DoFADetector
from research.r038_aspect_cw_deepfool.run import atomic_pack, load_pack, read, require_equal
from scripts.studies.sar_benchmark.evaluate_detectors import score
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


class RestoredSharedReferenceScore(SharedReferenceScore):
    """Reconstruct the original QP from stored PCA and exact reference identities."""

    def __init__(self, features, state, config):
        self.config = config
        self.transforms = state["transforms"]
        self.ids = state["reference_ids"]
        joined = self.embed(features)
        self.banks = joined[self.ids]
        self.gram = self.banks @ self.banks.transpose(1, 2) / joined.shape[1]
        self.gram += config["eta"] * torch.eye(self.gram.shape[-1], dtype=self.gram.dtype)
        self.solver = FixedSimplexQP(self.gram)
        self.max_gap = 0.0


@torch.no_grad()
def pooled_train(view, images, batch_size, device):
    result = []
    for batch in images.split(batch_size):
        _, maps = view.forward_with_stages(batch.to(device))
        result.append([F.adaptive_avg_pool2d(part, 1).flatten(1).cpu() for part in maps])
    return [torch.cat(parts) for parts in zip(*result)]


def restore(view, features, states, config, device):
    fitted = {}
    if "CSRD" in config["methods"]:
        fitted["CSRD"] = RestoredSharedReferenceScore(features, states["CSRD"], config["csrd"])
    if "MD" in config["methods"]:
        md = MahalanobisDetector(view, **config["md"])
        for key, value in states["MD"].items():
            setattr(md, key, value)
        fitted["MD"] = md
    if "LR" in config["methods"]:
        state = states["LR"]
        lr = upstream().LayerRegressionMLP(state["net.0.weight"].shape[1],
                                          state["net.4.weight"].shape[0], config["lr"]["hidden_dim"])
        lr.load_state_dict(state, strict=True)
        fitted["LR"] = lr.to(device).eval().requires_grad_(False)
    if "LID" in config["methods"]:
        state = states["LID"]
        lid = LIDDetector(view, config["lid"]["stages"], config["lid"]["neighbors"])
        lid.references = [features[s - 1][state["reference_ids"]].to(device) for s in lid.stages]
        for key in ("mean", "std", "weight", "bias"):
            setattr(lid, key, state[key])
        fitted["LID"] = lid
    if "DoFA" in config["methods"]:
        state = states["DoFA"]
        dofa = DoFADetector(view, config["dofa"], state["scan"])
        for key in ("mean", "std", "weight", "bias"):
            setattr(dofa, key, state[key])
        fitted["DoFA"] = dofa.eval()
    return fitted


@torch.no_grad()
def audit_legacy(view, images, fitted, settings, expected, expected_pred, folder, device):
    """Reproduce original capture AND cdist geometry before using deployment batches."""
    original = copy.deepcopy(settings)
    original["batch_size"] = settings["fitted_capture_batch_size"]
    original["methods"] = [method for method in settings["methods"] if method != "LID"]
    count = original["batch_size"] * 2
    predicted, values = score(view, images[:count].to(device), fitted, original)
    np.testing.assert_array_equal(predicted, expected_pred[:count])
    errors = {}
    for method, values_method in values.items():
        np.testing.assert_allclose(values_method, expected[method][:count], rtol=2e-4, atol=2e-5,
                                   err_msg=f"Restored {method}, original capture batch geometry")
        errors[method] = float(np.abs(values_method - expected[method][:count]).max())
    if "LID" in settings["methods"]:
        # Original score() computes cdist over ALL clean query features at once.
        # A 32-query cdist is numerically different despite identical features.
        features = pooled_train(view, images, original["batch_size"], device)
        lid = fitted["LID"]
        values_lid = linear_score(lid_vectors(features, lid, device), lid.mean, lid.std, lid.weight, lid.bias).numpy()
        np.testing.assert_allclose(values_lid, expected["LID"], rtol=2e-4, atol=2e-5,
                                   err_msg="Restored LID, full original clean query geometry")
        errors["LID"] = float(np.abs(values_lid - expected["LID"]).max())
    save_json(folder / "restoration_audit.json", {"legacy_capture_batch_size": original["batch_size"],
              "legacy_full_lid_query_n": len(images), "max_score_errors": errors})
    print("Legacy geometry restoration checks passed", flush=True)


def sources_for(config, name, attack_binding):
    merged, states, expected = None, {}, {}
    expected_prediction = None
    used = {}
    for raw in config["models"][name]["sources"]:
        directory = resolve_path(raw)
        stage = read(directory / "stage.json")
        require_equal(stage["status"], "complete", "Original detector stage")
        for filename in ("detectors.pt", "clean_scores.npz"):
            if filename in stage["artifacts"]:
                require_equal(sha256_file(directory / filename), stage["artifacts"][filename], "Original fitted artifact")
            elif filename != "detectors.pt":
                raise ValueError("Original stage lacks a clean-score checksum")
            # Legacy clean-only stages did not manifest detectors.pt. Its current hash
            # is pinned in this run and restored scores must match the manifested clean scores.
        original = read(directory / "evaluation_config.json")
        require_equal(original["model"], name, "Original classifier name")
        weight = resolve_path(original["checkpoint"])
        manifest = resolve_path(original["dataset_root"]) / "conversion_manifest.json"
        for path in (weight, manifest):
            require_equal(sha256_file(path), attack_binding["files"][str(path)], "Attack/detector input identity")
        if merged is None:
            merged = copy.deepcopy(original)
        else:
            for key in ("features", "fs", "md", "lr", "csrd", "lid", "dofa", "seed"):
                if key not in original:
                    continue
                if key in merged:
                    require_equal(original[key], merged[key], f"Original detector configuration {key}")
                else:
                    merged[key] = copy.deepcopy(original[key])
        payload = torch.load(directory / "detectors.pt", map_location="cpu", weights_only=True)
        with np.load(directory / "clean_scores.npz", allow_pickle=False) as saved:
            if expected_prediction is None:
                expected_prediction = saved["predictions"].copy()
            else:
                np.testing.assert_array_equal(expected_prediction, saved["predictions"])
            for method in original["methods"]:
                if method not in config["methods"]:
                    continue
                if method in used:
                    raise ValueError(f"Duplicate detector source {name}/{method}")
                used[method] = str(directory)
                expected[method] = saved[method].copy()
                if method in payload:
                    states[method] = payload[method]
    require_equal(set(used), set(config["methods"]), "Configured detector coverage")
    merged["fitted_capture_batch_size"] = merged["batch_size"]
    merged.update(methods=config["methods"], batch_size=config["score_batch_size"], device=config["device"])
    return merged, states, expected, expected_prediction, used


def write_results(output, rows, status):
    save_json(output / "metrics.json", rows)
    if rows:
        import csv
        keys = list(dict.fromkeys(key for row in rows for key in row))
        temporary = output / "metrics.tmp"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output / "metrics.csv")
    lines = ["# CW、DeepFool：九种检测方法的统一比较", "", f"状态：{status}。", "",
             "同一分类器的所有检测方法使用相同攻击图、1,925张评价图、500张正常校准图，"
             "分别按目标5%正常误报率定阈值。原检测器均从已有拟合结果恢复，不用测试攻击拟合或选参数。"
             "CW与DeepFool为普通L2分类攻击，不是检测器自适应攻击。",
             "CSRD为原线性版比较中的GAP/PCA三阶段共同拟合；Aspect-Subspace为本轮方位子空间检测器。"
             "LID、DoFA沿用训练侧PGD拟合；DoFA为项目MSTAR适配，搜索种群8、迭代3代、最多16个遮挡子样本。",
             "全输出AUROC使用全部正常评价图与全部攻击输出，成功子集AUROC只筛攻击侧；"
             "检出率以原图正确且攻击后错分的图为分母。另存双方均筛选的auroc_paper_protocol，避免混用。"]
    def fmt(x, percentage=False):
        return "—" if x is None else f"{100*x:.2f}%" if percentage else f"{x:.4f}"
    for model in dict.fromkeys(row["model"] for row in rows):
        for attack in ("deepfool", "cw"):
            group = [row for row in rows if row["model"] == model and row["attack"] == attack]
            if not group:
                continue
            lines += ["", f"## {model} / {attack}", "",
                      "| 检测方法 | 全输出AUROC | 成功子集AUROC | 成功攻击检出率 | 实际正常误报率 | 联合绕过率 |",
                      "|---|---:|---:|---:|---:|---:|"]
            for row in group:
                values = [fmt(row[k]) for k in ("auroc_all_generated", "auroc_successful_only")]
                values += [fmt(row[k], True) for k in ("tpr_on_successful_attacks", "clean_fpr", "joint_success_rate_on_clean_correct")]
                lines.append(f"| {row['method']} | " + " | ".join(values) + " |")
    lines += ["", "原始权重、数据清单、检测参数、干净分数、监督拟合划分和攻击缓存均记录SHA-256。"
              "恢复参数先按原捕获批次核验，LID另按原完整正常查询矩阵核验。"
              "正式评分统一32张部署批次，重新计算正常分数并只用固定正常校准集设阈值，记录与旧批次的数值差异。"
              "每个评分批次单独保存，可断点续跑；pilot只用于流程核验，不代表正式结果。"]
    (output / "实验记录.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def source_identity(config, attack_root):
    paths = {Path(__file__), attack_root / "binding.json", attack_root / "progress.json", attack_root / "metrics.csv"}
    for relative in ("research/r038_aspect_cw_deepfool/run.py", "research/r015_sar_benchmark/comparison.py",
                     "research/r015_sar_benchmark/dofa.py", "scripts/studies/sar_benchmark/evaluate_detectors.py",
                     "src/advdetect/detectors/baselines/sar.py", "src/advdetect/evaluation/metrics.py",
                     "src/advdetect/optimization/simplex.py", "src/advdetect/models/mstar.py",
                     "third_party/layer_regression/lr_modules.py"):
        paths.add(ROOT / relative)
    for entry in config["models"].values():
        for raw in entry["sources"]:
            directory = resolve_path(raw)
            for name in ("stage.json", "evaluation_config.json", "detectors.pt", "clean_scores.npz", "supervised_split.json"):
                if (directory / name).is_file():
                    paths.add(directory / name)
    return {str(path): sha256_file(path) for path in sorted(paths)}


def run(config, pilot=False, requested_models=None):
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    attack_root = resolve_path(config["attack_root"])
    require_equal(read(attack_root / "progress.json")["status"], "complete", "Attack generation completion")
    attack_binding = read(attack_root / "binding.json")
    attack_token = stable_hash(attack_binding)
    require_equal(attack_token, read(attack_root / "progress.json")["binding_token"], "Attack run binding")
    frozen = resolve_path(attack_binding["config"]["frozen_output_root"])
    for filename in ("split.json", "config.yaml"):
        path = frozen / filename
        require_equal(sha256_file(path), attack_binding["files"][str(path)], "Frozen split/config identity")
    split = read(frozen / "split.json")
    eval_ids = np.asarray(split["evaluation_ids"])
    cal_ids = np.asarray(split["calibration15_ids"])
    ids_all = np.arange(len(split["labels"]))
    require_equal(attack_binding["ids"], eval_ids.tolist(), "Attack evaluation split")
    if set(eval_ids) & set(cal_ids) or len(cal_ids) != 500 or len(eval_ids) != 1925:
        raise ValueError("Unexpected calibration/evaluation split")
    require_equal(config["score_batch_size"], attack_binding["config"]["score_batch_size"], "Deployment batch size")
    output = resolve_path(config["output_root"])
    if pilot:
        output = output / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    binding = {"config": config, "pilot": pilot, "source_files": source_identity(config, attack_root),
               "versions": {key: importlib.metadata.version(key) for key in ("torch", "torchattacks", "timm")}}
    token = stable_hash(binding)
    names = requested_models or list(config["models"])
    if set(names) - set(config["models"]):
        raise ValueError("Unknown requested classifier")
    with FileLock(output / "run.lock", timeout=0):
        if (output / "binding.json").is_file():
            require_equal(read(output / "binding.json"), binding, "Comparison configuration and sources")
        save_json(output / "binding.json", binding)
        (output / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        state_file = output / "progress.json"
        state = read(state_file) if state_file.is_file() else {"started_at": datetime.now().isoformat()}
        state.update(status="running")
        save_json(state_file, state)
        rows = read(output / "metrics.json") if (output / "metrics.json").is_file() else []
        try:
            for name in names:
                print(f"PREPARE {name} pilot={pilot}", flush=True)
                settings, states, expected, expected_pred, used = sources_for(config, name, attack_binding)
                root, classes, images, labels, entries = read_data({**settings, "split": "test"})
                _, train_classes, train, _, train_entries = read_data({**settings, "split": "train"})
                require_equal(classes, train_classes, "Training class order")
                require_equal(labels.tolist(), split["labels"], "Evaluation labels")
                require_equal([entry["path"] for entry in entries], split["test_paths"], "Evaluation paths")
                payload = torch.load(resolve_path(settings["checkpoint"]), map_location="cpu", weights_only=True)
                validate_classifier_dataset(payload, root)
                model = MstarClassifier(payload).eval().requires_grad_(False).to(config["device"])
                require_equal(model.classes, classes, "Classifier classes")
                view = FeatureView(model, settings["features"][name]).eval()
                features = pooled_train(view, train, settings["fitted_capture_batch_size"], config["device"])
                fitted = restore(view, features, states, settings, torch.device(config["device"]))
                folder = output / name
                folder.mkdir(exist_ok=True)
                save_json(folder / "detector_sources.json", used)
                audit_legacy(view, images, fitted, settings, expected, expected_pred, folder, torch.device(config["device"]))
                # Clean scoring uses the entire original ordering, including held-out calibration images.
                inputs = {"normal": images}
                for attack in ("deepfool", "cw"):
                    attack_folder = resolve_path(attack_binding["config"]["cache_root"]) / name / attack
                    chunks = []
                    batch_size = attack_binding["config"]["models"][name]["batch_size"]
                    for start in range(0, len(eval_ids), batch_size):
                        chosen = eval_ids[start:start+batch_size]
                        cached = load_pack(attack_folder / f"batch_{start:05d}.npz", chosen, attack_token)
                        if cached is None:
                            raise ValueError("Missing attack cache batch")
                        np.testing.assert_array_equal(cached[0]["labels"], labels[chosen].numpy())
                        chunks.append(cached[0]["images"])
                    inputs[attack] = torch.from_numpy(np.concatenate(chunks))
                results = {}
                for condition, data in inputs.items():
                    chosen_ids = ids_all if condition == "normal" else eval_ids
                    score_folder = folder / condition
                    score_folder.mkdir(exist_ok=True)
                    chunks = []
                    count = min(len(data), config["pilot_batches"]*config["score_batch_size"]) if pilot else len(data)
                    for start in range(0, count, config["score_batch_size"]):
                        stop = min(start + config["score_batch_size"], count)
                        batch_ids = chosen_ids[start:stop]
                        path = score_folder / f"batch_{start:05d}.npz"
                        cached = load_pack(path, batch_ids, token)
                        if cached is None:
                            print(f"SCORE {name} {condition} {start}/{count}", flush=True)
                            started = time.perf_counter()
                            predicted, scores = score(view, data[start:stop].to(config["device"]), fitted, settings)
                            values = {"ids": batch_ids, "predictions": predicted, **scores}
                            if not all(np.isfinite(values[key]).all() for key in config["methods"]):
                                raise ValueError("Nonfinite detector score")
                            atomic_pack(path, values, {"binding_token": token, "attack_seconds": time.perf_counter()-started})
                            cached = load_pack(path, batch_ids, token)
                        chunks.append(cached[0])
                        state.update(model=name, condition=condition, completed_samples=stop)
                        save_json(state_file, state)
                    values = {key: np.concatenate([item[key] for item in chunks]) for key in chunks[0]}
                    if condition == "normal":
                        np.testing.assert_array_equal(values["predictions"], expected_pred[:count])
                        audit = {}
                        for method in config["methods"]:
                            audit[method] = float(np.abs(values[method]-expected[method][:count]).max())
                        save_json(folder / "deployment_batch_drift.json", {"normal_n": count, "score_batch_size": config["score_batch_size"],
                                  "max_score_errors_vs_legacy_batches": audit})
                    else:
                        with np.load(attack_root / name / f"{condition}_scores.npz", allow_pickle=False) as archived:
                            np.testing.assert_array_equal(values["predictions"], archived["predictions"][:count])
                    results[condition] = values
                if pilot:
                    print(f"PILOT PASSED {name}: all eight detectors, normal/CW/DeepFool, restored score agreement", flush=True)
                    continue
                normal = results["normal"]
                calibrations = {method: calibrate_threshold(normal[method][cal_ids], .05) for method in config["methods"]}
                save_json(folder / "thresholds.json", calibrations)
                current = []
                for attack in ("deepfool", "cw"):
                    values = results[attack]
                    for method in config["methods"]:
                        current.append(dict(model=name, attack=attack, method=method,
                                            **detection_metrics(normal[method][eval_ids], values[method],
                                                                normal["predictions"][eval_ids], values["predictions"],
                                                                labels[eval_ids].numpy(), calibrations[method])))
                    # Include the frozen aspect results; no detector-specific threshold tuning on attacks.
                    source_metrics = read(attack_root / "metrics.json")
                    aspect_row = next(row for row in source_metrics if row["model"] == name and row["attack"] == attack)
                    current.append({key: aspect_row[key] for key in current[-1] if key != "method"}
                                   | {"method": "Aspect-Subspace"})
                rows = [row for row in rows if row["model"] != name] + current
                write_results(output, rows, "阶段结果")
                print(f"RESULT {name}: 2 attacks x 9 detectors complete", flush=True)
                del model, view, fitted, features, images, train, inputs, results
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            complete = pilot or len(rows) == len(config["models"])*2*(len(config["methods"])+1)
            state.update(status="complete" if complete else "partial", finished_at=datetime.now().isoformat())
            save_json(state_file, state)
            write_results(output, rows, "小规模流程检查完成，不是正式结果" if pilot else "全部完成" if complete else "部分完成")
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            save_json(state_file, state)
            write_results(output, rows, f"失败：{error!r}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/aspect_cw_deepfool_detectors.yaml")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    run(load_config(args.config), args.pilot, args.models)
