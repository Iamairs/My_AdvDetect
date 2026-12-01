"""Evaluate the shared-reference detector against standard AutoAttack.

Uses the same CIFAR-100 development calibration/evaluation identities as the
PGD run, with a 2,000-step QP forward for converged threshold and scores.
"""
from __future__ import annotations

import json
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.attacks import build_attack
from advdetect.datasets.cifar import make_loader
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json, seed_everything
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mechanisms.run_mechanisms import binding_for, context, make_detectors


@torch.inference_mode()
def score(detector, dataset, config, device, qp_steps, label):
    scores, logits, labels, ids = [], [], [], []
    started = time.perf_counter()
    for batch_no, (images, y, index) in enumerate(make_loader(dataset, config)):
        stage_logits, features = detector.features(images.to(device))
        _, value, _ = detector.objective(features, stage_logits.argmax(1), steps=qp_steps)
        scores.append(value.float().cpu()); logits.append(stage_logits.float().cpu())
        labels.append(y); ids.append(index)
        if batch_no == 0 or (batch_no + 1) % 25 == 0 or (batch_no + 1) * int(config["batch_size"]) >= len(dataset):
            print(f"{label} scored={min((batch_no+1)*int(config['batch_size']),len(dataset))}/{len(dataset)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    return {"scores": torch.cat(scores), "logits": torch.cat(logits),
            "labels": torch.cat(labels), "ids": torch.cat(ids)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/cifar100_resnet50_shared_reference_autoattack.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    directory = create_run(config, f"mechanisms-{config['dataset']['name']}-shared-autoattack")
    print(f"RUN_DIRECTORY={directory}", flush=True)
    try:
        seed_everything(int(config["seed"]))
        device, data, model, binding = context(config, directory)
        study = config["autoattack_study"]
        source_run = resolve_path(study["source_run"])
        detector = make_detectors(model, config, device)["shared"]
        payload = torch.load(resolve_path(study["detector_checkpoint"]), map_location="cpu", weights_only=True)
        if payload.get("format") != "advdetect_mechanism_v1" or payload.get("method") != "shared":
            raise ValueError("Unexpected shared-reference checkpoint format")
        expected_binding = binding_for("shared", config, binding)
        saved_binding = payload["binding"]
        if saved_binding == expected_binding:
            pass
        else:
            # The C10 detector predates the isolated CIFAR-100 split branch in
            # common.py. Accept that one source-hash difference only when every
            # model/data/split/method binding matches and HEAD reproduces the
            # exact common.py hash stored in the checkpoint.
            old = dict(saved_binding)
            new = dict(expected_binding)
            old_impl, new_impl = old.pop("implementation"), new.pop("implementation")
            if old != new:
                raise ValueError("CIFAR-10 checkpoint model/data/method binding differs")
            old_common = old_impl.pop("research\\mechanisms\\common.py", None)
            new_common = new_impl.pop("research\\mechanisms\\common.py", None)
            if old_impl != new_impl or old_common is None or old_common == new_common:
                raise ValueError("Checkpoint implementation binding differs beyond the reviewed common.py change")
            base_source = subprocess.run(["git", "show", "HEAD:research/mechanisms/common.py"],
                                         cwd=ROOT, check=True, capture_output=True).stdout
            if hashlib.sha256(base_source).hexdigest() != old_common:
                raise ValueError("Cannot verify legacy common.py hash from the repository base")
        detector.restore(payload["state"])
        detector.cfg["solver_steps"] = int(study["qp_steps"])
        detector.model.eval().requires_grad_(False)

        calibration = score(detector, data["dev_threshold"], config, device,
                            int(study["qp_steps"]), "calibration")
        threshold = calibrate_threshold(calibration["scores"].numpy(), float(config["evaluation"]["target_fpr"]))
        clean = score(detector, data["dev_evaluate"], config, device,
                      int(study["qp_steps"]), "clean-evaluation")

        attack_batch_size = int(config["batch_size"])
        attack_config = dict(config["attack"])
        attack = build_attack(model, attack_config)
        adversarial, attack_labels, attack_ids = [], [], []
        started = time.perf_counter()
        loader_config = {**config, "batch_size": attack_batch_size}
        for batch_no, (images, labels, ids) in enumerate(make_loader(data["dev_evaluate"], loader_config)):
            with torch.enable_grad():
                adv = attack(images.to(device), labels.to(device)).detach().float().cpu()
            eps = float(attack_config["epsilon"])
            linf = (adv - images).flatten(1).abs().amax(1)
            if linf.max() > eps + 1e-6 or adv.min() < 0 or adv.max() > 1:
                raise ValueError("AutoAttack output exceeds pixel or Linf bounds")
            adversarial.append(adv); attack_labels.append(labels); attack_ids.append(ids)
            if batch_no == 0 or (batch_no + 1) % 10 == 0 or (batch_no + 1) * attack_batch_size >= len(data["dev_evaluate"]):
                print(f"AutoAttack generated={min((batch_no+1)*attack_batch_size,len(data['dev_evaluate']))}/{len(data['dev_evaluate'])} elapsed={time.perf_counter()-started:.1f}s max_linf={float(linf.max()):.8f}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        adversarial = torch.cat(adversarial)
        attack_labels = torch.cat(attack_labels)
        attack_ids = torch.cat(attack_ids)
        if not torch.equal(clean["ids"], attack_ids) or not torch.equal(clean["labels"], attack_labels):
            raise ValueError("AutoAttack sample IDs or labels differ from clean evaluation")
        adv_dataset = torch.utils.data.TensorDataset(adversarial, attack_labels, attack_ids)

        class TensorRows(torch.utils.data.Dataset):
            def __len__(self): return len(adv_dataset)
            def __getitem__(self, index): return adv_dataset[index]

        adv = score(detector, TensorRows(), config, device, int(study["qp_steps"]), "AutoAttack-evaluation")
        metrics = detection_metrics(
            clean["scores"].numpy(), adv["scores"].numpy(), clean["logits"].argmax(1).numpy(),
            adv["logits"].argmax(1).numpy(), clean["labels"].numpy(), threshold)
        max_linf = float((adversarial - torch.stack([data["dev_evaluate"].source[i][0]
                          for i in data["dev_evaluate"].indices])).flatten(1).abs().amax(1).max())
        result = {
            "scope": f"exploratory {config['dataset']['name']}/{config['model']['arch']} standard AutoAttack on the same 1,000 development IDs as PGD",
            "attack": attack_config, "qp_steps": int(study["qp_steps"]),
            "calibration": threshold, "metrics": metrics, "max_linf": max_linf,
            "autoattack_elapsed_seconds": time.perf_counter() - started,
            "source_pgd_run": str(source_run),
            "sample_ids": clean["ids"].tolist(),
            "sample_ids_match_pgd_development": clean["ids"].tolist() == json.loads((source_run / "splits.json").read_text(encoding="utf-8"))["splits"]["dev_evaluate"]["indices"],
            "calibration_and_evaluation_disjoint": not (set(data["dev_threshold"].indices) & set(data["dev_evaluate"].indices)),
        }
        if not result["sample_ids_match_pgd_development"]:
            raise ValueError("The current development evaluation IDs differ from the PGD run")
        if not result["calibration_and_evaluation_disjoint"]:
            raise ValueError("Calibration and evaluation IDs overlap")
        save_json(directory / "autoattack_metrics.json", result)
        torch.save({"ids": clean["ids"], "labels": clean["labels"], "originals": torch.stack([
            data["dev_evaluate"].source[i][0] for i in data["dev_evaluate"].indices]),
            "adversarial": adversarial, "clean_scores": clean["scores"], "adversarial_scores": adv["scores"],
            "clean_logits": clean["logits"], "adversarial_logits": adv["logits"]}, directory / "evaluation.pt")
        print("AUTOATTACK RESULT " + json.dumps({k: v for k, v in result.items() if k != "sample_ids"}, ensure_ascii=False), flush=True)
        finish_run(directory, "complete")
    except BaseException as exc:
        finish_run(directory, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
