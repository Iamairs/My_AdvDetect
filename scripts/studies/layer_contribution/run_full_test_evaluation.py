"""Frozen full CIFAR-10 test evaluation for prespecified shared-reference layer variants."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from advdetect.attacks.standard.library import build_attack
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r005_layer_contribution.family import LayerFamily


def atomic_torch(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def dataset_fingerprint(dataset):
    digest = hashlib.sha256()
    digest.update(dataset.data.tobytes())
    digest.update(np.asarray(dataset.targets, dtype="<i8").tobytes())
    return digest.hexdigest()


def validate_indices(ids, expected_size, name, source_size=10000):
    ids = [int(x) for x in ids]
    if len(ids) != expected_size or len(set(ids)) != expected_size:
        raise ValueError(f"{name} must contain {expected_size} unique sample IDs")
    if min(ids) < 0 or max(ids) >= source_size:
        raise ValueError(f"{name} has IDs outside source range [0, {source_size})")
    return ids


def evaluate_scores(family, images, names, batch_size, device, steps):
    scores = {name: [] for name in names}
    predictions, labels, ids = [], [], []
    started = time.perf_counter()
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size].to(device)
        with torch.inference_mode():
            logits, values, gaps = family.evaluate(batch, names, steps=steps)
        for name in names:
            scores[name].append(values[name].float().cpu())
        predictions.append(logits.argmax(1).cpu())
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        done = min(start + len(batch), len(images))
        if start == 0 or done % (batch_size * 64) == 0 or done == len(images):
            gap_max = max(float(gaps[k].max()) for k in gaps) if gaps else 0.0
            print(f"scored={done}/{len(images)} elapsed={elapsed:.1f}s max_relative_fw_gap={gap_max:.3e}", flush=True)
    return {k: torch.cat(v).numpy() for k, v in scores.items()}, torch.cat(predictions).numpy()


def check_cache(cache, source, model, ids, expected_attack, config):
    required = {"ids", "labels", "originals", "adversarial"}
    if not required.issubset(cache):
        raise ValueError(f"{expected_attack} cache missing fields: {required - set(cache)}")
    cache_ids = validate_indices(cache["ids"].tolist(), len(cache["ids"]), f"{expected_attack} cache IDs")
    if set(cache_ids) != set(ids):
        raise ValueError(f"{expected_attack} cache does not cover the expected evaluation IDs")
    order = {sample_id: i for i, sample_id in enumerate(cache_ids)}
    positions = torch.tensor([order[i] for i in ids], dtype=torch.long)
    cache = {k: v[positions] if torch.is_tensor(v) and len(v) == len(cache_ids) else v for k, v in cache.items()}
    images = torch.stack([source[i][0] for i in ids])
    labels = torch.tensor([int(source.targets[i]) for i in ids])
    if not torch.equal(cache["labels"].long(), labels):
        raise ValueError(f"{expected_attack} cached labels disagree with CIFAR-10")
    torch.testing.assert_close(cache["originals"].float(), images, atol=0, rtol=0)
    if cache["adversarial"].dtype != torch.float32:
        raise ValueError(f"{expected_attack} adversarial cache must remain float32")
    epsilon = float(config["layer_study"][expected_attack]["epsilon"])
    max_linf = float((cache["adversarial"] - images).abs().flatten(1).amax(1).max())
    if max_linf > epsilon + 1e-6:
        raise ValueError(f"{expected_attack} cache exceeds Linf budget: {max_linf}")
    with torch.inference_mode():
        logits = []
        for start in range(0, len(images), int(config["layer_study"]["attack_batch_size"])):
            logits.append(model(images[start:start + config["layer_study"]["attack_batch_size"]].to(next(model.parameters()).device)).cpu())
    logits = torch.cat(logits)
    if "clean_logits" in cache:
        torch.testing.assert_close(cache["clean_logits"].float(), logits, atol=2e-5, rtol=2e-5)
    adv_logits = []
    with torch.inference_mode():
        for start in range(0, len(images), int(config["layer_study"]["attack_batch_size"])):
            adv_logits.append(model(cache["adversarial"][start:start + int(config["layer_study"]["attack_batch_size"])].to(next(model.parameters()).device)).cpu())
    return {"ids": torch.tensor(ids), "labels": labels, "originals": images,
            "clean_logits": logits, "adversarial": cache["adversarial"].float(),
            "adversarial_logits": torch.cat(adv_logits), "max_linf": max_linf}


def generate_missing(source, model, missing_ids, attack_config, name, directory, batch_size, device):
    path = directory / f"generated_{name}.pt"
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("ids", torch.empty(0, dtype=torch.long)).tolist() == missing_ids:
            print(f"resume generated {name}: {len(missing_ids)} cached IDs", flush=True)
            return saved
        raise ValueError(f"Existing generated {name} cache has different sample IDs")
    attack = build_attack(model, attack_config)
    dataset = Subset(source, missing_ids)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    ids_out, labels_out, originals_out, adv_out = [], [], [], []
    started = time.perf_counter()
    for batch_index, (images, labels) in enumerate(loader):
        start = batch_index * batch_size
        images, labels = images.to(device), labels.to(device)
        adversarial = attack(images, labels).detach().float().cpu()
        originals = images.float().cpu()
        if float((adversarial - originals).abs().flatten(1).amax(1).max()) > float(attack_config["epsilon"]) + 1e-6:
            raise ValueError(f"{name} generated batch exceeds epsilon")
        ids_out.extend(missing_ids[start:start + len(images)])
        labels_out.append(labels.cpu())
        originals_out.append(originals)
        adv_out.append(adversarial)
        print(f"generated {name}={len(ids_out)}/{len(missing_ids)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    saved = {"ids": ids_out, "labels": torch.cat(labels_out), "originals": torch.cat(originals_out),
             "adversarial": torch.cat(adv_out), "attack_config": attack_config}
    atomic_torch(saved, path)
    return saved


def metrics_for(clean_scores, attack_scores, labels, clean_predictions, adversarial_predictions, calibration):
    threshold = float(calibration["threshold"])
    correct = clean_predictions == labels
    successful = correct & (adversarial_predictions != labels)
    accepted = attack_scores <= threshold
    detected = ~accepted
    if not correct.any() or not successful.any():
        auroc = ap = None
    else:
        y = np.concatenate([np.zeros(int(correct.sum())), np.ones(int(successful.sum()))])
        score = np.concatenate([clean_scores[correct], attack_scores[successful]])
        auroc = float(roc_auc_score(y, score))
        ap = float(average_precision_score(y, score))
    return {
        "n": int(len(labels)), "clean_correct": int(correct.sum()),
        "successful_attacks": int(successful.sum()),
        "attack_success_rate_on_clean_correct": float(successful.sum() / correct.sum()) if correct.any() else None,
        "clean_fpr_all": float((clean_scores > threshold).mean()),
        "clean_correct_fpr": float((clean_scores[correct] > threshold).mean()) if correct.any() else None,
        "successful_attack_detection_rate": float(detected[successful].mean()) if successful.any() else None,
        "successful_attack_bypass_rate": float(accepted[successful].mean()) if successful.any() else None,
        "jasr0_single_attack": float((successful & accepted).sum() / correct.sum()) if correct.any() else None,
        "paper_protocol_auroc": auroc, "paper_protocol_aupr": ap,
    }


def run(config, directory):
    cfg = config["layer_study"]
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    seed = int(config["seed"])
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = choose_device(config["device"])
    model, model_meta = load_classifier(config, device)
    checkpoint_path = resolve_path(config["model"]["checkpoint"])
    checkpoint_sha = sha256_file(checkpoint_path)
    if checkpoint_sha != "d97590198806b22a668232f459da453e52c601ea7bf914fe9d51debbd1c9820b":
        raise ValueError(f"Classifier checkpoint differs from layer selection study: {checkpoint_sha}")
    train = CIFAR10(str(resolve_path(config["dataset"]["root"])), train=True, download=False, transform=ToTensor())
    test = CIFAR10(str(resolve_path(config["dataset"]["root"])), train=False, download=False, transform=ToTensor())
    train_sha, test_sha = dataset_fingerprint(train), dataset_fingerprint(test)
    source_layer_run = resolve_path(cfg["source_layer_run"])
    source_mechanism_run = resolve_path(cfg["source_mechanism_run"])
    state = torch.load(source_layer_run / "family_state.pt", map_location="cpu", weights_only=True)
    family = LayerFamily.restore(model, state["state"], device)
    names = list(cfg["candidate_variants"])
    if cfg["primary_variant"] not in names or any(name not in family.variants for name in names):
        raise ValueError("Candidate list must match the frozen layer-study family")
    family.cfg["solver_steps"] = int(cfg["solver_steps"])
    family.model.eval().requires_grad_(False)

    split_manifest = json.loads((source_mechanism_run / "splits.json").read_text(encoding="utf-8"))
    if split_manifest["classifier_training_indices"] != "unknown":
        raise ValueError("Unexpected classifier provenance metadata")
    calibration_ids = validate_indices(split_manifest["splits"][cfg["calibration_split"]]["indices"],
                                        5000, "calibration IDs", source_size=len(train))
    calibration_images = torch.stack([train[i][0] for i in calibration_ids])
    calibration_scores, calibration_predictions = evaluate_scores(
        family, calibration_images, names, int(cfg["solver_batch_size"]), device, int(cfg["solver_steps"]))
    calibrations = {name: calibrate_threshold(scores, float(cfg["target_fpr"]))
                    for name, scores in calibration_scores.items()}
    save_json(directory / "calibration.json", {
        "source": "reserved stratified CIFAR-10 official training subset; no official test samples",
        "indices_sha256": split_manifest["splits"][cfg["calibration_split"]]["sha256"],
        "classifier_training_indices_verified": False,
        "target_fpr": float(cfg["target_fpr"]), "variants": calibrations,
        "calibration_clean_correct": int(sum(1 for i, p in zip(calibration_ids, calibration_predictions) if int(train.targets[i]) == p)),
        "calibration_size": len(calibration_ids),
    })

    attack_root = resolve_path(cfg["source_attack_run"])
    pgd_path = attack_root / "test_pgd_8000_8px" / "pgd.pt"
    aa_path = attack_root / "test_autoattack_8000_8px" / "autoattack.pt"
    pgd_cache = torch.load(pgd_path, map_location="cpu", weights_only=True)
    aa_cache = torch.load(aa_path, map_location="cpu", weights_only=True)
    existing_ids = validate_indices(pgd_cache["ids"].tolist(), 8000, "cached PGD IDs")
    if set(existing_ids) != set(aa_cache["ids"].tolist()):
        raise ValueError("Cached PGD and AutoAttack IDs differ")
    missing_ids = sorted(set(range(10000)) - set(existing_ids))
    if len(missing_ids) != 2000:
        raise ValueError(f"Expected 2000 unevaluated attack IDs, found {len(missing_ids)}")
    save_json(directory / "provenance.json", {
        "scope": "full official CIFAR-10 test diagnostic after prior exploratory inspection; not blind confirmation",
        "dataset": "CIFAR-10", "classifier_architecture": config["model"]["arch"],
        "classifier_checkpoint_sha256": checkpoint_sha, "classifier_epoch": model_meta.get("epoch"),
        "train_data_sha256": train_sha, "test_data_sha256": test_sha,
        "test_size": len(test), "cached_attack_ids": 8000, "new_attack_ids": 2000,
        "cached_ids_sha256": hashlib.sha256(np.asarray(existing_ids, dtype="<i8").tobytes()).hexdigest(),
        "new_ids_sha256": hashlib.sha256(np.asarray(missing_ids, dtype="<i8").tobytes()).hexdigest(),
        "candidates": names, "primary_variant": cfg["primary_variant"],
        "layer_choice_source": str(source_layer_run / "report.md"),
        "solver_steps": int(cfg["solver_steps"]), "solver_batch_size": int(cfg["solver_batch_size"]),
        "classification_training_indices_verified": False,
    })

    clean_images = torch.stack([test[i][0] for i in range(10000)])
    labels = np.asarray(test.targets, dtype=np.int64)
    clean_scores, clean_predictions = evaluate_scores(
        family, clean_images, names, int(cfg["solver_batch_size"]), device, int(cfg["solver_steps"]))
    del clean_images
    attack_results = {}
    for attack_name in ("pgd", "autoattack"):
        cache = pgd_cache if attack_name == "pgd" else aa_cache
        ordered = check_cache(cache, test, model, existing_ids, attack_name, config)
        fresh = generate_missing(test, model, missing_ids, cfg[attack_name], attack_name, directory,
                                 int(cfg["attack_batch_size"]), device)
        images = [None] * 10000
        preds = [None] * 10000
        # All 10,000 rows are reconstructed by public test ID and every candidate is checked against the same clean input.
        for id_list, image_tensor in ((existing_ids, ordered["adversarial"]), (missing_ids, fresh["adversarial"])):
            for sample_id, image in zip(id_list, image_tensor):
                images[sample_id] = image
        if any(x is None for x in images):
            raise AssertionError(f"{attack_name} attack reconstruction is incomplete")
        adversarial = torch.stack(images)
        adv_scores, adv_predictions = evaluate_scores(
            family, adversarial, names, int(cfg["solver_batch_size"]), device, int(cfg["solver_steps"]))
        eps = float(cfg[attack_name]["epsilon"])
        max_linf = float((adversarial - torch.stack([test[i][0] for i in range(10000)])).abs().flatten(1).amax(1).max())
        if max_linf > eps + 1e-6:
            raise ValueError(f"{attack_name} full test cache violates epsilon: {max_linf}")
        result = {}
        for name in names:
            calibration = calibrations[name]
            result[name] = metrics_for(clean_scores[name], adv_scores[name], labels, clean_predictions,
                                       adv_predictions, calibration)
            result[name]["threshold"] = calibration["threshold"]
            result[name]["calibration_empirical_fpr"] = calibration["empirical_calibration_fpr"]
            result[name]["max_linf"] = max_linf
        attack_dir = directory / attack_name
        attack_dir.mkdir(exist_ok=True)
        atomic_torch({"ids": torch.arange(10000), "labels": torch.from_numpy(labels),
                      "adversarial": adversarial, "predictions": torch.from_numpy(adv_predictions),
                      "scores": {k: torch.from_numpy(v) for k, v in adv_scores.items()}}, attack_dir / "evaluation.pt")
        save_json(attack_dir / "metrics.json", result)
        attack_results[attack_name] = result
        print(f"FULL {attack_name} {json.dumps(result, ensure_ascii=False)}", flush=True)
        del adversarial
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {"scope": "full-test exploratory confirmation diagnostic; layer choice frozen before official test scoring",
               "primary_variant": cfg["primary_variant"], "calibration_source": "same held-out official-training subset for every variant and attack",
               "attacks_share_samples": True, "attacks_share_calibration_and_threshold_per_variant": True,
               "attack_results": attack_results}
    save_json(directory / "summary.json", summary)
    finish_run(directory, "complete")
    print("COMPLETE " + json.dumps({"directory": str(directory), "primary": cfg["primary_variant"]}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/layer_contribution/cifar10_layer_contribution_full_eval.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    directory = create_run(config, "layer-contribution-full-test")
    print(f"RUN_DIRECTORY={directory}", flush=True)
    try:
        run(config, directory)
    except BaseException as exc:
        finish_run(directory, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
