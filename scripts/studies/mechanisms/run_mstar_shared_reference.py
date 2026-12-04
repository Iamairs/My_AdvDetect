"""MSTAR / ResNet18 shared-reference full-test and adaptive attack study."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/studies/sar_layer_fusion")]

from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.datasets.mstar import validate_mstar_dataset, validate_classifier_dataset
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference import SharedReferenceDetector
from research.r002_shared_reference.qp import solve_simplex_qp
from run_probe_response import MstarClassifier


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)).reshape(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(float(std)).reshape(1, 1, 1, 1))

    def forward(self, x):
        return (x - self.mean.to(x)) / self.std.to(x)


class ImageFolderIndexed(Dataset):
    def __init__(self, path):
        validate_mstar_dataset(Path(path).parent)
        self.dataset = datasets.ImageFolder(str(path), transform=transforms.Compose([
            transforms.Grayscale(num_output_channels=1), transforms.ToTensor()]))
        self.classes = self.dataset.classes
        self.targets = [int(y) for _, y in self.dataset.samples]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, index


def make_data(config):
    root = resolve_path(config["dataset"]["root"])
    train = ImageFolderIndexed(root / config["dataset"]["fit_split"])
    val = ImageFolderIndexed(root / config["dataset"]["development_split"])
    test = ImageFolderIndexed(root / config["dataset"]["evaluation_split"])
    if train.classes != val.classes or train.classes != test.classes:
        raise ValueError("MSTAR class order differs across splits")
    rng = np.random.default_rng(int(config["dataset"]["split_seed"]))
    y = np.asarray(val.targets)
    n_cal = int(config["dataset"]["calibration_size"])
    ideal = np.bincount(y) * n_cal / len(y)
    alloc = np.floor(ideal).astype(int)
    for c in np.argsort(-(ideal - alloc), kind="stable")[:n_cal - alloc.sum()]:
        alloc[c] += 1
    cal, dev = [], []
    for c, count in enumerate(alloc):
        ids = rng.permutation(np.flatnonzero(y == c))
        cal.extend(ids[:count].tolist())
        dev.extend(ids[count:].tolist())
    rng.shuffle(cal)
    rng.shuffle(dev)
    splits = {"fit": train, "calibration": Subset(val, cal),
              "development": Subset(val, dev), "test": test}
    manifest = {"classes": train.classes, "sizes": {k: len(v) for k, v in splits.items()},
                "calibration_indices_in_validation": cal, "development_indices_in_validation": dev,
                "evaluation_source": "official 15-degree MSTAR test"}
    return splits, manifest


def load_model(config, device):
    checkpoint = resolve_path(config["model"]["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    validate_classifier_dataset(payload, resolve_path(config['dataset']['root']))
    model = MstarClassifier(payload)
    model.normalize = Normalize(payload["normalization_mean"], payload["normalization_std"])
    model.to(device).eval().requires_grad_(False)
    with torch.inference_mode():
        images = torch.stack([ImageFolderIndexed(
            resolve_path(config["dataset"]["root"]) / config["dataset"]["evaluation_split"])[i][0]
            for i in range(2)]).to(device)
        torch.testing.assert_close(model(images), model.forward_with_stages(images)[0])
    return model, {"checkpoint": str(checkpoint), "sha256": sha256_file(checkpoint),
                   "architecture": payload["architecture"], "classes": payload["class_names"],
                   "normalization_mean": payload["normalization_mean"],
                   "normalization_std": payload["normalization_std"],
                   "best_epoch": payload["best_epoch"],
                   "validation_accuracy": payload["best_validation_accuracy"],
                   "forward_equivalence_verified": True}


def make_loader(data, cfg, device):
    return DataLoader(data, batch_size=int(cfg["batch_size"]), shuffle=False,
                      num_workers=int(cfg.get("num_workers", 0)), pin_memory=device.type == "cuda")


def score(detector, x, steps):
    if x.requires_grad and torch.is_grad_enabled():
        detector._grams.clear()
    logits, z = detector.features(x)
    classes = logits.argmax(1).detach()
    gram, linear, constant = detector.objective(z, classes, return_terms=True)
    with torch.no_grad():
        w, _, gap = solve_simplex_qp(gram.detach(), linear.detach(), constant.detach(), steps)
    value = (w * (torch.bmm(gram, w[..., None]).squeeze(-1) - 2 * linear)).sum(1) + constant
    return logits, value, gap


@torch.inference_mode()
def collect(detector, data, cfg, device, steps, name):
    rows = {k: [] for k in ("scores", "logits", "labels", "ids", "gaps")}
    for i, (x, y, ids) in enumerate(make_loader(data, cfg, device)):
        logits, value, gap = score(detector, x.to(device), steps)
        for key, v in (("scores", value), ("logits", logits), ("labels", y), ("ids", ids), ("gaps", gap)):
            rows[key].append(v.cpu())
        done = min((i + 1) * int(cfg["batch_size"]), len(data))
        if i == 0 or (i + 1) % 20 == 0 or done == len(data):
            print(f"{name}: {done}/{len(data)}", flush=True)
    return {k: torch.cat(v) for k, v in rows.items()}


def metrics(clean, adv, threshold):
    y = clean["labels"]
    cp, ap = clean["logits"].argmax(1), adv["logits"].argmax(1)
    correct, successful = cp.eq(y), cp.eq(y) & ap.ne(y)
    detected = adv["scores"] > threshold
    cs, ads = clean["scores"][correct], adv["scores"][successful]
    truth = np.r_[np.zeros(len(cs)), np.ones(len(ads))]
    values = np.r_[cs.numpy(), ads.numpy()]
    return {"num_samples": len(y), "clean_correct": int(correct.sum()),
            "successful_attacks": int(successful.sum()),
            "attack_success_rate_on_clean_correct": float(successful.sum() / max(int(correct.sum()), 1)),
            "clean_fpr_all": float((clean["scores"] > threshold).float().mean()),
            "clean_fpr_clean_correct": float((clean["scores"][correct] > threshold).float().mean()) if correct.any() else None,
            "successful_attack_detection_rate": float(detected[successful].float().mean()) if successful.any() else None,
            "successful_attack_bypass_rate": float((~detected[successful]).float().mean()) if successful.any() else None,
            "paper_protocol_auroc": float(roc_auc_score(truth, values)) if len(ads) else None,
            "paper_protocol_aupr": float(average_precision_score(truth, values)) if len(ads) else None}


def standard_attack(model, detector, data, cfg, device, kind):
    import torchattacks
    eps = float(cfg["attack"]["epsilon"])
    if kind == "pgd":
        attack = torchattacks.PGD(model, eps=eps, alpha=float(cfg["attack"]["pgd_step_size"]),
                                  steps=int(cfg["attack"]["pgd_steps"]), random_start=True)
    else:
        attack = torchattacks.AutoAttack(model, norm="Linf", eps=eps, version="standard",
                                         n_classes=10, verbose=False)
    xs, ls, ss = [], [], []
    for start in range(0, len(data["test"]), int(cfg["attack_batch_size"])):
        end = min(start + int(cfg["attack_batch_size"]), len(data["test"]))
        x = torch.stack([data["test"][i][0] for i in range(start, end)]).to(device)
        y = torch.tensor([int(data["test"][i][1]) for i in range(start, end)], device=device)
        with torch.enable_grad():
            adv = attack(x, y).detach()
        with torch.inference_mode():
            logits, values, _ = score(detector, adv, int(cfg["shared"]["final_solver_steps"]))
        xs.append(adv.cpu()); ls.append(logits.cpu()); ss.append(values.cpu())
        print(f"{kind}: {end}/{len(data['test'])}", flush=True)
    return torch.cat(xs), torch.cat(ls), torch.cat(ss)


def adaptive_batch(detector, originals, labels, warm, threshold, scale, attack_cfg, solver_steps, final_steps):
    eps, alpha = float(attack_cfg["epsilon"]), float(attack_cfg["step_size"])
    best_wrong = originals.detach().clone()
    best_wrong_score = torch.full((len(labels),), torch.inf, device=originals.device)
    best_accept = originals.detach().clone()
    best_accept_score = torch.full_like(best_wrong_score, torch.inf)
    current = warm.detach().clone()
    for step in range(int(attack_cfg["steps"]) + 1):
        with torch.no_grad():
            logits, values, _ = score(detector, current, solver_steps)
            wrong = logits.argmax(1).ne(labels)
            norm = (current - originals).flatten(1).abs().amax(1)
            valid = norm.le(eps + 1e-6) & current.flatten(1).amin(1).ge(0) & current.flatten(1).amax(1).le(1)
            wrong &= valid
            improve = wrong & values.lt(best_wrong_score)
            best_wrong[improve] = current[improve]; best_wrong_score[improve] = values[improve]
            accepted = wrong & values.le(threshold) & torch.isfinite(values)
            improve_accept = accepted & values.lt(best_accept_score)
            best_accept[improve_accept] = current[improve_accept]; best_accept_score[improve_accept] = values[improve_accept]
            if torch.isfinite(best_accept_score).all() or step == int(attack_cfg["steps"]):
                break
        with torch.enable_grad():
            x = current.detach().requires_grad_(True)
            logits, values, _ = score(detector, x, solver_steps)
            true = logits.gather(1, labels[:, None]).squeeze(1)
            other = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1)
            cls = F.relu(float(attack_cfg["kappa"]) - (other - true)) / logits.detach().std(1, unbiased=False).clamp_min(1.0)
            penalty = F.relu((values - threshold) / max(scale, 1e-8) + float(attack_cfg["acceptance_slack"]))
            grad = torch.autograd.grad((cls + float(attack_cfg["lambda_score"]) * penalty).sum(), x)[0]
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Non-finite adaptive gradient")
        with torch.no_grad():
            current = x - alpha * grad.sign()
            current = torch.maximum(torch.minimum(current, originals + eps), originals - eps).clamp(0, 1)
    select_accept = torch.isfinite(best_accept_score)
    result = torch.where(select_accept[:, None, None, None], best_accept, best_wrong)
    with torch.no_grad():
        logits, values, gaps = score(detector, result, final_steps)
    return result.detach(), logits.detach(), values.detach(), gaps.detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/mstar_resnet18_shared_reference.yaml")
    parser.add_argument("--skip-autoattack", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_dir = create_run(cfg, "mechanisms-mstar-resnet18-shared-reference")
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    try:
        seed_everything(int(cfg["seed"])); torch.set_num_threads(int(cfg["cpu_threads"]))
        device = choose_device(cfg["device"])
        data, manifest = make_data(cfg)
        save_json(run_dir / "splits.json", manifest)
        model, classifier_info = load_model(cfg, device)
        save_json(run_dir / "classifier.json", classifier_info)
        detector = SharedReferenceDetector(model, cfg["shared"], device)
        fit_info = detector.fit(data["fit"], cfg)
        torch.save({"state": detector.state(), "fit": fit_info,
                    "classifier_sha256": classifier_info["sha256"]}, run_dir / "shared_detector.pt")
        calibration = collect(detector, data["calibration"], cfg, device, cfg["shared"]["solver_steps"], "calibration")
        threshold_info = calibrate_threshold(calibration["scores"].numpy(), float(cfg["evaluation"]["target_fpr"]))
        threshold = float(threshold_info["threshold"])
        save_json(run_dir / "threshold.json", threshold_info)
        clean = collect(detector, data["test"], cfg, device, cfg["shared"]["final_solver_steps"], "official test clean")
        torch.save(clean, run_dir / "test_clean_scores.pt")
        report = {"scope": "exploratory; MSTAR 15-degree test was previously inspected during mechanism research",
                  "classifier": classifier_info, "fit": fit_info, "threshold": threshold_info,
                  "protocol": {"epsilon": cfg["attack"]["epsilon"], "official_test_used": True}}
        test_images = torch.stack([data["test"][i][0] for i in range(len(data["test"]))])
        for kind in ("pgd", "autoattack"):
            if kind == "autoattack" and args.skip_autoattack:
                continue
            adv, logits, values = standard_attack(model, detector, data, cfg, device, kind)
            norm = (adv - test_images).flatten(1).abs().amax(1)
            adv_info = {"logits": logits, "scores": values, "labels": clean["labels"], "linf": norm}
            report[kind] = metrics(clean, adv_info, threshold)
            torch.save({"ids": clean["ids"], "labels": clean["labels"], "originals": test_images,
                        "adversarial": adv, "clean_logits": clean["logits"], "clean_scores": clean["scores"],
                        "adversarial_logits": logits, "adversarial_scores": values,
                        "threshold": threshold, "epsilon": cfg["attack"]["epsilon"], "linf": norm},
                       run_dir / f"test_{kind}.pt")
        correct_ids = torch.where(clean["logits"].argmax(1).eq(clean["labels"]))[0]
        limit = int(cfg["attack"]["adaptive_limit"])
        if limit > 0:
            correct_ids = correct_ids[:limit]
        original = test_images[correct_ids]
        labels = clean["labels"][correct_ids].to(device)
        warm_all = torch.load(run_dir / "test_pgd.pt", map_location="cpu", weights_only=True)["adversarial"]
        warm = warm_all[correct_ids].to(device)
        adaptive_cfg = {"epsilon": cfg["attack"]["epsilon"], "step_size": cfg["attack"]["adaptive_step_size"],
                        "steps": cfg["attack"]["adaptive_steps"], "lambda_score": cfg["attack"]["adaptive_lambda_score"],
                        "kappa": cfg["attack"]["adaptive_kappa"], "acceptance_slack": cfg["attack"]["adaptive_acceptance_slack"]}
        xs, ls, ss, gaps = [], [], [], []
        for start in range(0, len(correct_ids), int(cfg["attack_batch_size"])):
            end = min(start + int(cfg["attack_batch_size"]), len(correct_ids))
            x, logits, values, gap = adaptive_batch(
                detector, original[start:end].to(device), labels[start:end], warm[start:end],
                threshold, threshold_info["score_scale"], adaptive_cfg,
                int(cfg["shared"]["adaptive_solver_steps"]), int(cfg["shared"]["final_solver_steps"]))
            xs.append(x.cpu()); ls.append(logits.cpu()); ss.append(values.cpu()); gaps.append(gap.cpu())
            print(f"adaptive: {end}/{len(correct_ids)}", flush=True)
        adv = torch.cat(xs); logits = torch.cat(ls); values = torch.cat(ss)
        adaptive_clean = {k: v[correct_ids] for k, v in clean.items()}
        adaptive_info = {"logits": logits, "scores": values, "labels": clean["labels"][correct_ids],
                         "linf": (adv - original).flatten(1).abs().amax(1)}
        report["adaptive_pgd"] = metrics(adaptive_clean, adaptive_info, threshold)
        report["adaptive_pgd"].update({"adaptive_samples": len(correct_ids), "attack": adaptive_cfg,
            "max_relative_fw_gap": float((torch.cat(gaps) / (1 + values.abs())).max())})
        torch.save({"ids": clean["ids"][correct_ids], "labels": adaptive_info["labels"],
                    "originals": original, "adversarial": adv, "clean_logits": adaptive_clean["logits"],
                    "clean_scores": adaptive_clean["scores"], "adversarial_logits": logits,
                    "adversarial_scores": values, "threshold": threshold,
                    "epsilon": cfg["attack"]["epsilon"], "linf": adaptive_info["linf"]},
                   run_dir / "test_adaptive_pgd.pt")
        report["elapsed_seconds"] = time.perf_counter() - started
        save_json(run_dir / "mechanism_metrics.json", report)
        finish_run(run_dir, "complete")
        print("MSTAR SHARED REFERENCE RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(run_dir, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
