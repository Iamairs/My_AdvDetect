"""Independently re-score saved detector-specific adaptive witnesses."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from advdetect.datasets.cifar import IndexedSubset
from advdetect.detectors.baselines.lr import LayerRegressionDetector
from advdetect.detectors.proposed.jad import JADDetector
from advdetect.evaluation.metrics import detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference import SharedReferenceDetector
from research.r002_shared_reference.qp import solve_simplex_qp
from scripts.studies.mechanisms.run_mechanisms import binding_for, context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--lr-jad-run-dir", help="Optional separate LR/JAD run; include shared when supplied")
    args = parser.parse_args()
    source = resolve_path(args.run_dir)
    config = load_config(source / "config.yaml")
    audit = create_run(config, "audit-detector-specific-partial")
    try:
        device, data, model, binding = context(config, audit)
        model.eval().requires_grad_(False)
        shared = SharedReferenceDetector(model, config["shared"], device)
        shared_path = resolve_path(config["detector_specific_adaptive"]["shared_checkpoint"])
        payload = torch.load(shared_path, map_location="cpu", weights_only=True)
        if payload["binding"] != binding_for("shared", config, binding):
            raise ValueError("Shared detector checkpoint binding mismatch")
        shared.restore(payload["state"])
        shared.cfg["solver_steps"] = 2000

        lr = LayerRegressionDetector(model, load_config("configs/detectors/baselines/lr/lr_resnet50_cifar100.yaml")["detector"], device)
        checkpoint = torch.load(resolve_path(config["detector_specific_adaptive"]["lr_checkpoint"]), map_location="cpu", weights_only=True)
        if checkpoint["binding"]["classifier_sha256"] != binding["classifier_sha256"]:
            raise ValueError("LR classifier hash mismatch")
        lr.restore(checkpoint["state"])
        jad = JADDetector(model, load_config("configs/detectors/proposed/jad/jad_resnet50_cifar100.yaml")["detector"], device)
        lr_jad_run = resolve_path(args.lr_jad_run_dir) if args.lr_jad_run_dir else source
        results = {}
        method_runs = [("lr", lr, lr_jad_run), ("jad", jad, lr_jad_run)]
        if args.lr_jad_run_dir:
            method_runs.insert(0, ("shared", shared, source))
        for name, detector, method_run in method_runs:
            method_config = load_config(method_run / "config.yaml")
            method_study = method_config["detector_specific_adaptive"]
            batch_size = int(method_study["batch_size"])
            epsilon = float(method_study["attack"]["epsilon"])
            witness = torch.load(method_run / "witnesses" / f"{name}.pt", map_location="cpu", weights_only=True)
            ids, labels = witness["ids"], witness["labels"]
            if len(ids) != 64 or len(set(ids.tolist())) != 64 or not set(ids.tolist()) <= set(data["dev_evaluate"].indices):
                raise ValueError("Invalid evaluation IDs")
            subset = IndexedSubset(data["dev_evaluate"].source, ids.tolist(), "independent_audit")
            clean_scores, adv_scores, clean_pred, adv_pred, norms = [], [], [], [], []
            with torch.inference_mode():
                for start in range(0, len(ids), batch_size):
                    rows = [subset[i] for i in range(start, min(start + batch_size, len(ids)))]
                    clean = torch.stack([r[0] for r in rows]).to(device)
                    y = torch.tensor([int(r[1]) for r in rows])
                    torch.testing.assert_close(y, labels[start:start + len(rows)])
                    adv = witness["images"][start:start + len(rows)].to(device)
                    if name == "shared":
                        def shared_score(x):
                            if torch.is_grad_enabled() and x.requires_grad:
                                detector._grams.clear()
                            logits, z = detector.features(x)
                            classes = logits.argmax(1).detach()
                            gram, linear, constant = detector.objective(z, classes, return_terms=True)
                            with torch.no_grad():
                                weights, _, _ = solve_simplex_qp(gram.detach(), linear.detach(), constant.detach(), 2000)
                            score = (weights * (torch.bmm(gram, weights[..., None]).squeeze(-1) - 2 * linear)).sum(1) + constant
                            return logits, score
                        clean_logit, clean_value = shared_score(clean)
                        adv_logit, adv_value = shared_score(adv)
                    else:
                        clean_value, adv_value = detector.score(clean), detector.score(adv)
                        clean_logit, adv_logit = model(clean), model(adv)
                    clean_scores.append(clean_value.cpu()); adv_scores.append(adv_value.cpu())
                    clean_pred.append(clean_logit.argmax(1).cpu()); adv_pred.append(adv_logit.argmax(1).cpu())
                    norms.append((adv - clean).flatten(1).abs().amax(1).cpu())
                    if adv.min() < 0 or adv.max() > 1:
                        raise ValueError("Invalid input range")
            clean_scores, adv_scores = torch.cat(clean_scores), torch.cat(adv_scores)
            clean_pred, adv_pred, norms = torch.cat(clean_pred), torch.cat(adv_pred), torch.cat(norms)
            correct = clean_pred.eq(labels)
            success = correct & adv_pred.ne(labels) & norms.le(epsilon + 1e-6)
            if not correct.all() or not success.all():
                raise ValueError(f"Not all examples are verified clean-correct successful attacks for {name}")
            max_difference = (adv_scores - witness["scores"]).abs().max().item()
            if max_difference > 1e-5:
                raise ValueError(f"Saved vs recomputed {name} score mismatch: {max_difference}")
            calibration = json.loads((method_run / f"{name}_adaptive_metrics.json").read_text(encoding="utf-8"))["calibration"]
            metrics = detection_metrics(clean_scores.numpy(), adv_scores.numpy(), clean_pred.numpy(),
                                        adv_pred.numpy(), labels.numpy(), calibration)
            results[name] = {"num_clean_correct": int(correct.sum()), "num_successful_attacks": int(success.sum()),
                             "epsilon": epsilon, "batch_size": batch_size, "source_run": str(method_run),
                             "paper_protocol_auroc": metrics["auroc_paper_protocol"],
                             "threshold": calibration["threshold"], "target_fpr": calibration["target_fpr"],
                             "clean_fpr": metrics["clean_fpr"],
                             "tpr_on_successful_attacks": metrics["tpr_on_successful_attacks"],
                             "attack_escape_rate_on_successful_attacks": metrics["attack_escape_rate_on_successful_attacks"],
                             "max_linf": float(norms.max()), "max_score_difference": max_difference,
                             "clean_scores": clean_scores.tolist(), "adversarial_scores": adv_scores.tolist(),
                             "clean_score_mean": float(clean_scores.mean()), "adversarial_score_mean": float(adv_scores.mean())}
            print(f"{name}: AUROC={results[name]['paper_protocol_auroc']:.6f} success={int(success.sum())}/64", flush=True)
        report = {"source_run": str(source), "lr_jad_run": str(lr_jad_run),
                  "scope": "independent true-score audit at each method's configured budget and batch size", "methods": results}
        save_json(audit / "partial_auroc_audit.json", report)
        save_json(source / "partial_auroc_audit.json", {"audit_run": str(audit), **report})
        finish_run(audit, "complete")
    except BaseException as exc:
        finish_run(audit, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
