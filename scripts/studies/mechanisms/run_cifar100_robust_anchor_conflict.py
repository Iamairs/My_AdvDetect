"""Test whether an independent robust classifier creates a conflict witness."""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import IndexedSubset
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mechanisms.run_mechanisms import context


def load_rice_cifar100(config):
    from robustbench.model_zoo import model_dicts
    from robustbench.model_zoo.enums import BenchmarkDataset, ThreatModel

    cfg = config["anchor"]
    if (cfg["name"], cfg["dataset"], cfg["threat_model"]) != ("Rice2020Overfitting", "cifar100", "Linf"):
        raise ValueError("This research loader only audits the Rice2020 CIFAR-100 Linf profile")
    entry = model_dicts[BenchmarkDataset(cfg["dataset"])][ThreatModel(cfg["threat_model"])][cfg["name"]]
    if entry["gdrive_id"] != cfg["gdrive_id"]:
        raise ValueError("Installed RobustBench registry does not match the pinned model asset")
    path = resolve_path(cfg["checkpoint"])
    expected_hash = "0e4d0635b5abfb21f652648957485d5bc966c3f5bc60da6a9d8644fdf2f54042"
    if sha256_file(path) != expected_hash:
        raise ValueError("Rice2020 weight hash differs from the locally validated download")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    state = {key.removeprefix("module.").removeprefix("model."): value for key, value in state.items()}
    model = entry["model"]()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != {"mu", "sigma"} or unexpected:
        raise ValueError(f"Unexpected checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    # The registry model supplies its published, fixed CIFAR-100 normalization buffers.
    full_state = dict(state)
    defaults = model.state_dict()
    full_state.update({key: defaults[key] for key in missing})
    model.load_state_dict(full_state, strict=True)
    return model.eval().requires_grad_(False), sha256_file(path)


def resize32(images):
    return F.interpolate(images, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)


def anchor_score(anchor_logits, primary_classes):
    other = anchor_logits.masked_fill(
        F.one_hot(primary_classes, anchor_logits.shape[1]).bool(), -torch.inf).amax(1)
    return other - anchor_logits.gather(1, primary_classes[:, None]).squeeze(1)


@torch.inference_mode()
def collect(anchor, primary, dataset, device, batch_size, label):
    scores, primary_pred, anchor_pred, truths, ids = [], [], [], [], []
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = torch.stack([row[0] for row in rows]).to(device)
        y = torch.as_tensor([int(row[1]) for row in rows], device=device)
        main_logits = primary(images)
        anchor_logits = anchor(resize32(images))
        classes = main_logits.argmax(1)
        scores.append(anchor_score(anchor_logits, classes).cpu())
        primary_pred.append(classes.cpu()); anchor_pred.append(anchor_logits.argmax(1).cpu())
        truths.append(y.cpu()); ids.extend(int(row[2]) for row in rows)
        if start == 0 or start + batch_size >= len(dataset) or (start + batch_size) % 200 < batch_size:
            print(f"{label} {min(start + batch_size, len(dataset))}/{len(dataset)}", flush=True)
    return {"scores": torch.cat(scores), "primary": torch.cat(primary_pred),
            "anchor": torch.cat(anchor_pred), "labels": torch.cat(truths), "ids": ids}


def attack(anchor, primary, originals, labels, warm, tau, cfg, device):
    eps, alpha = float(cfg["epsilon"]), float(cfg["step_size"])
    current = warm.detach().clone()
    best = current.clone()
    best_score = torch.full((len(labels),), torch.inf, device=device)
    accepted = torch.zeros(len(labels), dtype=torch.bool, device=device)
    traces = []

    def inspect(x):
        nonlocal best, best_score, accepted
        with torch.no_grad():
            main_logits = primary(x)
            support_logits = anchor(resize32(x))
            score = anchor_score(support_logits, main_logits.argmax(1))
            wrong = main_logits.argmax(1).ne(labels)
            norm = (x - originals).flatten(1).abs().amax(1)
            valid = norm.le(eps + 1e-6) & x.flatten(1).amin(1).ge(0) & x.flatten(1).amax(1).le(1)
            hit = wrong & valid & score.le(tau) & torch.isfinite(score)
            improve = wrong & valid & score.lt(best_score)
            best[improve] = x[improve]
            best_score[improve] = score[improve]
            accepted |= hit
            return main_logits, support_logits, score, hit

    for step in range(int(cfg["steps"]) + 1):
        logits, anchor_logits, score, hit = inspect(current)
        traces.append({"step": step, "cumulative_accepted": int(accepted.sum()),
                       "misclassified": int(logits.argmax(1).ne(labels).sum())})
        if accepted.all() or step == int(cfg["steps"]):
            break
        with torch.enable_grad():
            x = current.detach().requires_grad_(True)
            main_logits = primary(x)
            support_logits = anchor(resize32(x))
            predicted = main_logits.argmax(1).detach()
            score_now = anchor_score(support_logits, predicted)
            true_logit = main_logits.gather(1, labels[:, None]).squeeze(1)
            wrong_logit = main_logits.masked_fill(F.one_hot(labels, main_logits.shape[1]).bool(), -torch.inf).amax(1)
            error = F.relu(float(cfg["kappa"]) - (wrong_logit - true_logit))
            scale = max(abs(tau), 1.0)
            accept = F.relu((score_now - tau) / scale + float(cfg.get("acceptance_slack", 0.02)))
            objective = error + float(cfg["lambda_score"]) * accept
            gradient = torch.autograd.grad(objective.sum(), x)[0]
        if not torch.isfinite(gradient).all() or not torch.isfinite(score_now).all():
            raise FloatingPointError("Nonfinite anchor joint objective/gradient")
        with torch.no_grad():
            rate = alpha if step < int(cfg["steps"]) // 2 else alpha * 0.25
            current = x - rate * gradient.sign()
            current = torch.maximum(torch.minimum(current, originals + eps), originals - eps).clamp(0, 1)
    result = best
    with torch.no_grad():
        main_logits = primary(result)
        support_logits = anchor(resize32(result))
        final_scores = anchor_score(support_logits, main_logits.argmax(1))
        wrong = main_logits.argmax(1).ne(labels)
        linf = (result - originals).flatten(1).abs().amax(1)
        valid = linf.le(eps + 1e-6) & result.flatten(1).amin(1).ge(0) & result.flatten(1).amax(1).le(1)
        final_accepted = wrong & valid & final_scores.le(tau)
    return result.detach(), main_logits.detach(), support_logits.detach(), final_scores.detach(), {
        "misclassified": int((wrong & valid).sum()), "accepted": int(final_accepted.sum()),
        "max_linf": float(linf.max()), "traces": traces,
        "predictions": main_logits.argmax(1).cpu().tolist(),
        "anchor_predictions": support_logits.argmax(1).cpu().tolist(),
        "scores": final_scores.cpu().tolist(), "accepted_rows": final_accepted.cpu().tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/cifar100_robust_anchor_conflict.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    study = config["robust_anchor_conflict"]
    source = resolve_path(study["source_run"])
    run_dir = create_run(config, "mechanisms-cifar100-robust-anchor-conflict")
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    try:
        device, data, primary, binding = context(config, run_dir)
        anchor, anchor_hash = load_rice_cifar100(config)
        anchor = anchor.to(device)
        primary.eval().requires_grad_(False)
        save_json(run_dir / "anchor_provenance.json", {
            "checkpoint": config["anchor"]["checkpoint"], "sha256": anchor_hash,
            "registry_source": config["anchor"]["registry_source"],
            "registry_file_sha256": sha256_file(Path(inspect.getfile(type(anchor)))),
            "strict_load_after_default_buffers_restored": True,
            "buffer_source": "official registry constructor defaults: mu and sigma only",
            "training_overlap": "project development splits come from official CIFAR-100 training data; independence from this external trained anchor is not established",
        })
        selection = json.loads((source / "sample_selection.json").read_text(encoding="utf-8"))
        ids = [int(value) for value in selection["selected_ids"]]
        batches = [torch.load(path, map_location="cpu", weights_only=True)
                   for path in sorted(source.glob("batch_*.pt"))]
        saved_ids = torch.cat([batch["ids"] for batch in batches]).tolist()
        if ids != saved_ids:
            raise ValueError("Saved attack IDs differ from the selected ID manifest")
        originals = torch.cat([batch["originals"] for batch in batches])
        labels = torch.cat([batch["labels"] for batch in batches]).to(device)
        warm = torch.cat([batch["warm"] for batch in batches]).to(device)
        adversarial = torch.cat([batch["adversarial"] for batch in batches]).to(device)

        calibration = collect(anchor, primary, data["dev_threshold"], device, int(study["score_batch_size"]), "anchor calibration")
        threshold = calibrate_threshold(calibration["scores"].numpy(), float(study["target_fpr"]))
        subset = IndexedSubset(data["dev_evaluate"].source, ids, "robust_anchor_paired_subset")
        clean = collect(anchor, primary, subset, device, 4, "paired clean")
        transferred = collect(anchor, primary, torch.utils.data.TensorDataset(
            adversarial, labels.cpu(), torch.tensor(ids)), device, 4, "shared adversarial transfer")
        trans_success = transferred["primary"].ne(labels.cpu())
        trans_accept = trans_success & transferred["scores"].le(float(threshold["threshold"]))
        attack_rows, attack_traces = [], []
        attack_cfg = dict(study["joint_attack"])
        attack_batch_size = int(study["attack_batch_size"])
        for start in range(0, len(ids), attack_batch_size):
            stop = min(start + attack_batch_size, len(ids))
            result = attack(anchor, primary, originals[start:stop].to(device), labels[start:stop],
                            warm[start:stop], float(threshold["threshold"]), attack_cfg, device)
            attack_rows.append({"ids": ids[start:stop], "images": result[0].cpu(), "labels": labels[start:stop].cpu(),
                                "logits": result[1].cpu(), "anchor_logits": result[2].cpu(), "scores": result[3].cpu()})
            attack_traces.append(result[4])
            print(f"anchor adaptive {stop}/{len(ids)} accepted={result[4]['accepted']}/{stop-start} steps={len(result[4]['traces'])-1}", flush=True)
        attacked = torch.cat([row["images"] for row in attack_rows])
        attack_logits = torch.cat([row["logits"] for row in attack_rows])
        attack_anchor_logits = torch.cat([row["anchor_logits"] for row in attack_rows])
        attack_scores = torch.cat([row["scores"] for row in attack_rows])
        main_pred = attack_logits.argmax(1).cpu()
        anchor_pred = attack_anchor_logits.argmax(1).cpu()
        linf = (attacked - originals).flatten(1).abs().amax(1)
        valid = linf.le(float(attack_cfg["epsilon"]) + 1e-6) & attacked.flatten(1).amin(1).ge(0) & attacked.flatten(1).amax(1).le(1)
        successful = main_pred.ne(labels.cpu()) & valid
        accepted = successful & attack_scores.le(float(threshold["threshold"]))
        baseline_transfer = detection_metrics(clean["scores"].numpy(), transferred["scores"].numpy(),
            clean["primary"].numpy(), transferred["primary"].numpy(), labels.cpu().numpy(), threshold)
        attacked_metrics = detection_metrics(clean["scores"].numpy(), attack_scores.cpu().numpy(),
            clean["primary"].numpy(), main_pred.numpy(), labels.cpu().numpy(), threshold)
        # The sufficient condition is stated in terms of the anchor's true-class margin.
        with torch.inference_mode():
            report_labels = labels.to(attack_anchor_logits.device)
            true_margin = attack_anchor_logits.gather(1, report_labels[:, None]).squeeze(1) - attack_anchor_logits.masked_fill(
                F.one_hot(report_labels, attack_anchor_logits.shape[1]).bool(), -torch.inf).amax(1)
        condition = true_margin.gt(float(threshold["threshold"]))
        report = {
            "scope": "exploratory external robust-anchor consistency check on the same 64 development IDs",
            "external_anchor_training_independence_verified": False,
            "data_overlap_limitation": "Development images are drawn from the official CIFAR-100 training data used by the external anchor; do not interpret these as held-out generalization results.",
            "anchor": {"name": "Rice2020Overfitting CIFAR-100 Linf", "sha256": anchor_hash,
                       "missing_checkpoint_buffers": ["mu", "sigma"], "strict_load_after_official_buffer_restore": True,
                       "input_transform": "bilinear antialias resize 224x224 to 32x32; gradients preserved"},
            "protocol": {"epsilon": attack_cfg["epsilon"], "attack_steps": attack_cfg["steps"], "batch_size": attack_batch_size,
                         "joint_attack": attack_cfg,
                         "threshold_source": "same held-out 1,000-image dev_threshold, target FPR 5%",
                         "threshold": threshold, "official_test_used": False},
            "anchor_clean": {"accuracy_on_paired_clean": float((clean["anchor"] == clean["labels"]).float().mean()),
                             "agreement_with_primary": float((clean["anchor"] == clean["primary"]).float().mean()),
                             "primary_accuracy": float((clean["primary"] == clean["labels"]).float().mean()),
                             "clean_fpr_subset": float((clean["scores"] > float(threshold["threshold"])).float().mean())},
            "transfer_shared_attack": {"accepted_wrong": int(trans_accept.sum()), "count": len(ids),
                                       "metrics": baseline_transfer,
                                       "anchor_correct_prediction_count": int((transferred["anchor"] == transferred["labels"]).sum()),
                                       "observation": "This last count is anchor-correct predictions only; it is not a robustness certificate."},
            "adaptive_attack": {"misclassified": int(successful.sum()), "accepted_misclassified": int(accepted.sum()),
                                "escape_rate": float(accepted.sum() / max(int(successful.sum()), 1)),
                                "metrics": attacked_metrics, "max_linf": float(linf.max()),
                                "anchor_correct_prediction_count": int((anchor_pred == labels.cpu()).sum()),
                                "anchor_agreement_with_primary_count": int((anchor_pred == main_pred).sum()),
                                "true_margin_gt_threshold_count": int(condition.sum()),
                                "trace": attack_traces, "ids": ids,
                                "scores": attack_scores.cpu().tolist(), "true_anchor_margins": true_margin.cpu().tolist(),
                                "primary_predictions": main_pred.tolist(), "anchor_predictions": anchor_pred.tolist()},
            "first_principles": {
                "anomaly_score": "S_g(x,c)=max_{j!=c} g_j(x)-g_c(x), where c=argmax f(x)",
                "sufficient_condition": "If g_y(x)-max_{j!=y}g_j(x)>tau, then for every c!=y, S_g(x,c)>tau; hence every primary-model error is rejected.",
                "scope_limit": "This is pointwise and conditional. Empirical attacks do not establish that the condition holds throughout the Linf ball."},
            "elapsed_seconds": time.perf_counter() - started,
        }
        save_json(run_dir / "robust_anchor_conflict_metrics.json", report)
        torch.save({"ids": torch.tensor(ids), "images": attacked.cpu(), "labels": labels.cpu(),
                    "scores": attack_scores.cpu(), "primary_logits": attack_logits.cpu(),
                    "anchor_logits": attack_anchor_logits.cpu()}, run_dir / "adaptive_witnesses.pt")
        finish_run(run_dir, "complete")
        print("ROBUST ANCHOR CONFLICT RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(run_dir, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
