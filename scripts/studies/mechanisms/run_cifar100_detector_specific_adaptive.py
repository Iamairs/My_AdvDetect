"""Attack each detector/fusion on the same CIFAR-100/ResNet50 witness IDs."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.attacks import build_attack
from advdetect.datasets.cifar import make_loader
from advdetect.detectors.baselines.lr import LayerRegressionDetector
from advdetect.detectors.proposed.jad import JADDetector, jpeg_batch
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import create_run, finish_run, save_json, seed_everything
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference import SharedReferenceDetector
from research.r002_shared_reference.qp import solve_simplex_qp
from scripts.studies.mechanisms.run_mechanisms import binding_for, context


def shared_score_grad(detector, x, steps=2000):
    if x.requires_grad and torch.is_grad_enabled():
        detector._grams.clear()
    logits, z = detector.features(x)
    classes = logits.argmax(1).detach()
    gram, linear, constant = detector.objective(z, classes, return_terms=True)
    with torch.no_grad():
        weights, _, _ = solve_simplex_qp(gram.detach(), linear.detach(), constant.detach(), steps)
    score = (weights * (torch.bmm(gram, weights[..., None]).squeeze(-1) - 2 * linear)).sum(1) + constant
    return logits, score


def lr_score(detector, x):
    return detector.model(x), detector.score(x)


def jad_score_bpda(detector, x):
    """Exact JPEG forward, identity backward (BPDA) for the adaptive attack."""
    captured = {}
    handles = []
    modules = dict(detector.model.named_modules())
    for name in (detector.first_layer, detector.last_layer):
        handles.append(modules[name].register_forward_hook(
            lambda _m, _i, output, name=name: captured.__setitem__(name, output)))
    try:
        _ = detector.model(x)
        first_clean, last_clean = captured[detector.first_layer].flatten(1), captured[detector.last_layer].flatten(1)
        captured.clear()
        jpeg_exact = jpeg_batch(x.detach(), detector.quality).to(x.device)
        jpeg_ste = x + (jpeg_exact - x).detach()
        _ = detector.model(jpeg_ste)
        first_jpeg, last_jpeg = captured[detector.first_layer].flatten(1), captured[detector.last_layer].flatten(1)
    finally:
        for handle in handles:
            handle.remove()
    d1 = (first_clean - first_jpeg).norm(p=2, dim=1)
    dn = (last_clean - last_jpeg).norm(p=2, dim=1)
    return detector.model(x), dn / d1.clamp_min(detector.eps)


def build_score_functions(shared, lr, jad, mode, cfg):
    if mode == "shared":
        return lambda x, grad: shared_score_grad(shared, x, 2000)
    if mode == "lr":
        return lambda x, grad: lr_score(lr, x)
    if mode == "jad":
        return lambda x, grad: jad_score_bpda(jad, x) if grad else (jad.model(x), jad.score(x))
    shared_mean, shared_std, lr_mean, lr_std = cfg["shared_mean"], cfg["shared_std"], cfg["lr_mean"], cfg["lr_std"]
    if mode == "shared_lr_max":
        def score(x, grad):
            sl = shared_score_grad(shared, x, 2000)[0:2] if grad else shared_score_grad(shared, x, 2000)
            ll = lr_score(lr, x)
            return sl[0], torch.maximum((sl[1] - shared_mean) / shared_std, (ll[1] - lr_mean) / lr_std)
        return score
    if mode == "shared_lr_bonferroni":
        st, lt, ss, ls = cfg["shared_tau"], cfg["lr_tau"], cfg["shared_scale"], cfg["lr_scale"]
        def score(x, grad):
            sl_logits, sl = shared_score_grad(shared, x, 2000)
            ll_logits, ll = lr_score(lr, x)
            return sl_logits, torch.maximum((sl - st) / ss, (ll - lt) / ls)
        return score
    raise ValueError(mode)


def attack_batch(score_fn, model, originals, labels, warm, tau, scale, cfg, mode):
    eps, alpha = float(cfg["epsilon"]), float(cfg["step_size"])
    warm_norm = (warm - originals).flatten(1).abs().amax(1)
    if (not torch.isfinite(warm).all() or warm_norm.max() > eps + 1e-6
            or warm.min() < 0 or warm.max() > 1):
        raise ValueError("Warm-start image is outside the configured perturbation budget/range")
    # A smaller budget may leave some rows without a successful attack.
    # Return the original for those rows; never call a failed row successful.
    best_wrong = originals.detach().clone()
    best_wrong_score = torch.full((len(labels),), torch.inf, device=originals.device)
    best_accept = warm.detach().clone()
    best_accept_score = torch.full_like(best_wrong_score, torch.inf)
    generator = torch.Generator(device=originals.device).manual_seed(int(cfg["seed"]) + len(labels) * 17)
    traces = []

    def observe(x):
        nonlocal best_wrong, best_wrong_score, best_accept, best_accept_score
        with torch.no_grad():
            logits, score = score_fn(x, False)
            pred = logits.argmax(1)
            valid = (x - originals).flatten(1).abs().amax(1).le(eps + 1e-6)
            valid &= x.flatten(1).amin(1).ge(0) & x.flatten(1).amax(1).le(1)
            wrong = pred.ne(labels) & valid
            update = wrong & score.lt(best_wrong_score)
            best_wrong[update], best_wrong_score[update] = x[update], score[update]
            accepted = wrong & score.le(tau) & torch.isfinite(score)
            update = accepted & score.lt(best_accept_score)
            best_accept[update], best_accept_score[update] = x[update], score[update]
            return int(accepted.sum()), int(wrong.sum()), torch.isfinite(best_accept_score).all().item()

    observe(warm)
    for restart in range(int(cfg["restarts"])):
        if torch.isfinite(best_accept_score).all():
            break
        for lam in cfg["lambda_score"]:
            if torch.isfinite(best_accept_score).all():
                break
            if restart == 0 and lam == cfg["lambda_score"][0]:
                current = warm.detach().clone()
            else:
                noise = (2 * torch.rand(originals.shape, generator=generator, device=originals.device) - 1) * eps
                current = (originals + noise).clamp(0, 1)
            for step in range(int(cfg["steps"]) + 1):
                accepted, wrong, all_accepted = observe(current)
                if all_accepted:
                    traces.append({"restart": restart, "lambda": float(lam), "step": step,
                                   "accepted": accepted, "wrong": wrong,
                                   "early_stop": "all rows have verified accepted witnesses"})
                    break
                if step == int(cfg["steps"]):
                    traces.append({"restart": restart, "lambda": float(lam), "step": step,
                                   "accepted": accepted, "wrong": wrong})
                    break
                with torch.enable_grad():
                    x = current.detach().requires_grad_(True)
                    logits, score = score_fn(x, True)
                    true = logits.gather(1, labels[:, None]).squeeze(1)
                    other = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1)
                    wrong_margin = other - true
                    classification = F.relu(float(cfg["kappa"]) - wrong_margin) / logits.detach().std(1, unbiased=False).clamp_min(1.0)
                    penalty = F.relu((score - tau) / max(scale, 1e-8) + float(cfg["acceptance_slack"]))
                    objective = classification + float(lam) * penalty
                    gradient = torch.autograd.grad(objective.sum(), x)[0]
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError(f"Nonfinite {mode} adaptive gradient")
                with torch.no_grad():
                    rate = alpha if step < int(cfg["steps"]) // 2 else alpha * 0.25
                    current = x - rate * gradient.sign()
                    current = torch.maximum(torch.minimum(current, originals + eps), originals - eps).clamp(0, 1)
            if torch.isfinite(best_accept_score).all():
                break
    accepted_rows = torch.isfinite(best_accept_score)
    result = torch.where(accepted_rows[:, None, None, None], best_accept, best_wrong)
    with torch.no_grad():
        logits, score = score_fn(result, False)
        pred = logits.argmax(1)
        linf = (result - originals).flatten(1).abs().amax(1)
        valid = linf.le(eps + 1e-6) & result.flatten(1).amin(1).ge(0) & result.flatten(1).amax(1).le(1)
        successful = pred.ne(labels) & valid
        accepted = successful & score.le(tau)
    return result.detach(), logits.detach(), score.detach(), {
        "successful": int(successful.sum()), "accepted": int(accepted.sum()),
        "max_linf": float(linf.max()), "traces": traces,
    }


@torch.inference_mode()
def collect_scores(score_fn, dataset, device, batch_size):
    scores, predictions, labels, ids = [], [], [], []
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        x = torch.stack([r[0] for r in rows]).to(device)
        logits, value = score_fn(x, False)
        scores.append(value.cpu()); predictions.append(logits.argmax(1).cpu())
        labels.append(torch.tensor([int(r[1]) for r in rows])); ids.extend(int(r[2]) for r in rows)
    return torch.cat(scores), torch.cat(predictions), torch.cat(labels), torch.tensor(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/studies/mechanisms/cifar100_detector_specific_adaptive.yaml")
    parser.add_argument("--run-dir", help="Resume an existing run and its budget-verified witness batches")
    args = parser.parse_args()
    config = load_config(args.config)
    study = config["detector_specific_adaptive"]
    run_dir = resolve_path(args.run_dir) if args.run_dir else create_run(config, "mechanisms-cifar100-detector-specific-adaptive")
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    try:
        seed_everything(int(config["seed"]))
        device, data, model, binding = context(config, run_dir)
        model.eval().requires_grad_(False)
        shared = SharedReferenceDetector(model, config["shared"], device)
        shared_payload = torch.load(resolve_path(study["shared_checkpoint"]), map_location="cpu", weights_only=True)
        if shared_payload["binding"] != binding_for("shared", config, binding):
            raise ValueError("Shared checkpoint binding mismatch")
        shared.restore(shared_payload["state"])
        lr_cfg = load_config("configs/detectors/baselines/lr/lr_resnet50_cifar100.yaml")["detector"]
        lr = LayerRegressionDetector(model, lr_cfg, device)
        lr_payload = torch.load(resolve_path(study["lr_checkpoint"]), map_location="cpu", weights_only=True)
        lr.restore(lr_payload["state"])
        jad_cfg = load_config("configs/detectors/proposed/jad/jad_resnet50_cifar100.yaml")["detector"]
        jad = JADDetector(model, jad_cfg, device)

        # Calibrate all atomic scores on one frozen threshold split.
        source = resolve_path(study["source_run"])
        source_cache = torch.load(source / "calibration_clean_scores.pt", map_location="cpu", weights_only=True)
        atomic = {}
        shared_cal = source_cache["cal_scores"].numpy()
        atomic["shared"] = {"cal": shared_cal,
                            "threshold": calibrate_threshold(shared_cal, float(study["calibration_fpr"]))}
        for mode, detector in (("lr", lr), ("jad", jad)):
            fn = build_score_functions(shared, lr, jad, mode, {})
            score, pred, labels, ids = collect_scores(fn, data["dev_threshold"], device, int(study["score_batch_size"]))
            atomic[mode] = {"cal": score.numpy(), "threshold": calibrate_threshold(score.numpy(), float(study["calibration_fpr"]))}
        fusion_cfg = {
            "shared_mean": float(atomic["shared"]["cal"].mean()), "shared_std": max(float(atomic["shared"]["cal"].std()), 1e-8),
            "lr_mean": float(atomic["lr"]["cal"].mean()), "lr_std": max(float(atomic["lr"]["cal"].std()), 1e-8),
            "shared_tau": float(calibrate_threshold(atomic["shared"]["cal"], .025)["threshold"]),
            "lr_tau": float(calibrate_threshold(atomic["lr"]["cal"], .025)["threshold"]),
            "shared_scale": float(calibrate_threshold(atomic["shared"]["cal"], .025)["score_scale"]),
            "lr_scale": float(calibrate_threshold(atomic["lr"]["cal"], .025)["score_scale"]),
        }
        fusion_cal = {}
        lr_cal = atomic["lr"]["cal"]
        max_cal = np.maximum((shared_cal - fusion_cfg["shared_mean"]) / fusion_cfg["shared_std"],
                             (lr_cal - fusion_cfg["lr_mean"]) / fusion_cfg["lr_std"])
        fusion_cal["shared_lr_max"] = calibrate_threshold(max_cal, .05)
        bonf_cal = torch.maximum((torch.from_numpy(atomic["shared"]["cal"]) - fusion_cfg["shared_tau"]) / fusion_cfg["shared_scale"],
                                 (torch.from_numpy(atomic["lr"]["cal"]) - fusion_cfg["lr_tau"]) / fusion_cfg["lr_scale"])
        fusion_cal["shared_lr_bonferroni"] = {"threshold": 0.0, "target_fpr": .05, "score_scale": max(float(bonf_cal.std()), 1e-8),
                                               "empirical_calibration_fpr": float((bonf_cal > 0).float().mean()),
                                               "reject_rule": "score > 0"}

        selection = json.loads((source / "sample_selection.json").read_text(encoding="utf-8"))["selected_ids"]
        batches = [torch.load(path, map_location="cpu", weights_only=True) for path in sorted(source.glob("batch_*.pt"))]
        originals = torch.cat([b["originals"] for b in batches])
        warm = torch.cat([b["warm"] for b in batches])
        labels = torch.cat([b["labels"] for b in batches])
        if len(selection) != len(originals) or [int(x) for x in torch.cat([b["ids"] for b in batches]).tolist()] != [int(x) for x in selection]:
            raise ValueError("Source witness IDs are not aligned")
        warm_cfg = study.get("warm_start")
        if warm_cfg is not None:
            attack_epsilon = float(study["attack"]["epsilon"])
            if float(warm_cfg["epsilon"]) != attack_epsilon:
                raise ValueError("Warm-start PGD and adaptive attacks must use the same epsilon")
            pgd = build_attack(model, warm_cfg)
            regenerated = []
            for start in range(0, len(originals), int(study["batch_size"])):
                stop = min(start + int(study["batch_size"]), len(originals))
                seed_everything(int(study["attack"]["seed"]) + start)
                x = originals[start:stop].to(device)
                with torch.enable_grad():
                    candidate = pgd(x, labels[start:stop].to(device)).detach()
                norm = (candidate - x).flatten(1).abs().amax(1)
                if (not torch.isfinite(candidate).all() or norm.max() > attack_epsilon + 1e-6
                        or candidate.min() < 0 or candidate.max() > 1):
                    raise ValueError("Regenerated PGD warm start violates the attack budget/range")
                regenerated.append(candidate.cpu())
            warm = torch.cat(regenerated)
            torch.save({"ids": torch.tensor(selection), "images": warm, "attack": warm_cfg}, run_dir / "pgd_warm_start.pt")
            print(f"Regenerated {len(warm)} PGD warm starts at epsilon={attack_epsilon:.9f}", flush=True)
        paired = torch.utils.data.TensorDataset(originals, labels, torch.tensor(selection))
        methods = tuple(study.get("methods", ("lr", "jad", "shared_lr_max", "shared_lr_bonferroni")))
        allowed = {"shared", "lr", "jad", "shared_lr_max", "shared_lr_bonferroni"}
        if not methods or len(set(methods)) != len(methods) or not set(methods) <= allowed:
            raise ValueError("methods must contain distinct supported detector names")
        clean_cache = {}
        for mode in methods:
            fn = build_score_functions(shared, lr, jad, mode, fusion_cfg)
            clean_cache[mode] = collect_scores(fn, paired, device, int(study["batch_size"]))

        attack_cfg = dict(study["attack"])
        reports, witness_dir = {}, run_dir / "witnesses"
        witness_dir.mkdir(exist_ok=True)
        for mode in methods:
            if mode == "jad":
                tau, scale = float(atomic["jad"]["threshold"]["threshold"]), float(atomic["jad"]["threshold"]["score_scale"])
            elif mode in fusion_cal:
                tau, scale = float(fusion_cal[mode]["threshold"]), float(fusion_cal[mode]["score_scale"])
            else:
                tau, scale = float(atomic[mode]["threshold"]["threshold"]), float(atomic[mode]["threshold"]["score_scale"])
            fn = build_score_functions(shared, lr, jad, mode, fusion_cfg)
            adv_images, adv_logits, adv_scores, traces = [], [], [], []
            for start in range(0, len(originals), int(study["batch_size"])):
                stop = min(start + int(study["batch_size"]), len(originals))
                batch_path = witness_dir / f"{mode}_batch_{start:04d}.pt"
                if batch_path.is_file():
                    cached = torch.load(batch_path, map_location="cpu", weights_only=True)
                    if (cached["ids"].tolist() != [int(v) for v in selection[start:stop]]
                            or float(cached["epsilon"]) != float(attack_cfg["epsilon"])):
                        raise ValueError(f"Cached adaptive batch identity/budget mismatch: {batch_path}")
                    adv, logits, score, trace = cached["images"], cached["logits"], cached["scores"], cached["trace"]
                else:
                    adv, logits, score, trace = attack_batch(fn, model, originals[start:stop].to(device), labels[start:stop].to(device),
                                                             warm[start:stop].to(device), tau, scale, attack_cfg, mode)
                    torch.save({"images": adv.cpu(), "logits": logits.cpu(), "scores": score.cpu(),
                                "labels": labels[start:stop], "ids": torch.tensor(selection[start:stop]),
                                "trace": trace, "epsilon": attack_cfg["epsilon"]}, batch_path)
                adv_images.append(adv.cpu()); adv_logits.append(logits.cpu()); adv_scores.append(score.cpu()); traces.append(trace)
                print(f"{mode}: {stop}/{len(originals)} accepted={trace['accepted']}/{stop-start} success={trace['successful']}/{stop-start}", flush=True)
            adv_images, adv_logits, adv_scores = torch.cat(adv_images), torch.cat(adv_logits), torch.cat(adv_scores)
            clean_scores, clean_pred, clean_labels, _ = clean_cache[mode]
            calibration = atomic[mode]["threshold"] if mode in atomic else fusion_cal[mode]
            metrics = detection_metrics(clean_scores.numpy(), adv_scores.numpy(), clean_pred.numpy(), adv_logits.argmax(1).numpy(), labels.numpy(), calibration)
            reports[mode] = {"attack_scope": "detector-specific adaptive attack",
                            "metrics": metrics, "calibration": calibration, "traces": traces,
                            "bpda": mode == "jad", "sample_count": len(originals)}
            torch.save({"images": adv_images, "logits": adv_logits, "scores": adv_scores, "labels": labels, "ids": torch.tensor(selection)}, witness_dir / f"{mode}.pt")
            save_json(run_dir / f"{mode}_adaptive_metrics.json", reports[mode])
        # Shared result was already generated by a direct shared-specific attack; include it for comparison.
        source_metrics = json.loads((source / "adaptive_metrics.json").read_text(encoding="utf-8"))
        if study.get("include_prior_shared", True) and "shared" not in methods:
            if float(source_metrics["protocol"]["epsilon"]) != float(study["attack"]["epsilon"]):
                raise ValueError("Cannot include a shared result from a different attack budget")
            reports["shared"] = {"attack_scope": "direct shared-specific adaptive attack (independent prior run)",
                                 "metrics": source_metrics["metrics"], "calibration": source_metrics["calibration"],
                                 "source_run": str(source)}
        result = {"scope": "same 64 CIFAR-100/ResNet50 clean-correct development IDs; each detector attacked against its own score",
                  "methods": {k: {"definition": {"shared": "cross-layer common-reference residual", "lr": "layer regression residual MSE", "jad": "JPEG feature-change ratio; BPDA used for attack gradient", "shared_lr_max": "max of standardized shared and LR scores", "shared_lr_bonferroni": "max of per-component 2.5% standardized excesses"}[k], **v} for k, v in reports.items()},
                  "official_test_used": False, "fusion_calibration": fusion_cfg,
                  "elapsed_seconds": time.perf_counter() - started}
        save_json(run_dir / "detector_specific_adaptive_metrics.json", result)
        finish_run(run_dir, "complete")
        print("DETECTOR SPECIFIC ADAPTIVE RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        finish_run(run_dir, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
