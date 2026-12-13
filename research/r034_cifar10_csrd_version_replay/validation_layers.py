"""Select frozen CSRD layer combinations using labeled validation outputs."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.attacks.standard.library import build_attack
from advdetect.datasets.cifar import build_data
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import fit_transform, transform
from research.r034_cifar10_csrd_version_replay.mechanism import capture, load_arrays, same_scores, solve
from research.r034_cifar10_csrd_version_replay.run import GapScore, MODEL
from scripts.studies.cifar100.compare_imagenet_transfer import auc_tpr
from scripts.studies.cifar100.evaluate_detectors import FeatureView, labels, native_images, read_cache, read_json, write_csv


def dev_images(model, data, config, device, out):
    settings = config["layer_selection"]
    attack_name = settings["validation_attack"]
    attack_config = {"name": attack_name, **config["attacks"][attack_name]}
    seed_everything(settings["validation_seed"])
    y = labels(data)
    clean = native_images(data, np.arange(len(y)))
    # Use the existing dataset-only benchmark attack on the held-out validation split.
    attack = build_attack(model, attack_config)
    clean_prediction, changed, changed_prediction = [], [], []
    start = perf_counter()
    for x, truth in zip(clean.split(attack_config["batch_size"]), y.split(attack_config["batch_size"]), strict=True):
        x, truth = x.to(device), truth.to(device)
        with torch.no_grad():
            clean_prediction.append(model(x).argmax(1).cpu())
        with torch.enable_grad():
            result = attack(x, truth).detach()
        if (not torch.isfinite(result).all() or float(result.min()) < 0 or float(result.max()) > 1
                or float((result - x).abs().max()) > attack_config["epsilon"] + 1e-6):
            raise ValueError("Validation cache violated pixel or perturbation bounds")
        changed.append(result.cpu())
        with torch.no_grad():
            changed_prediction.append(model(result).argmax(1).cpu())
    adv = torch.cat(changed)
    cp, ap = torch.cat(clean_prediction).numpy(), torch.cat(changed_prediction).numpy()
    successful = (cp == y.numpy()) & (ap != y.numpy())
    np.savez_compressed(out / f"validation_{attack_name}.npz", images=adv.numpy(), indices=np.asarray(data.indices),
                        labels=y.numpy(), clean_prediction=cp, attack_prediction=ap, successful=successful)
    print(f"Validation {attack_name}: {int(successful.sum())} successes / {len(y)}, {perf_counter()-start:.1f}s", flush=True)
    return clean, adv, cp, ap, successful


def get_embeddings(view, images, fit, device, batch):
    values = capture(view, images, list(fit), device, batch)
    return {layer: transform(feature, fit[layer]).double() for layer, feature in values.items()}


def detector(layers, banks, eta):
    return GapScore(layers, [], [banks[layer] for layer in layers], eta)


def search(view, model, data, config, banks, fit, out):
    target = config["evaluation"]["target_fpr"]
    batch = config["evaluation"]["batch_size"]
    device, options = choose_device(config["device"]), config["layer_selection"]
    clean, adv, cp, ap, success = dev_images(model, data["selection"], config, device, out)
    clean_z, adv_z = [get_embeddings(view, x, fit, device, batch) for x in (clean, adv)]
    clean_score, positive_score = {}, {}
    rows, choices = [], {}
    for depth in options["candidate_layer_counts"]:
        for layers in combinations(fit, depth):
            key = "+".join(layers)
            choices[key] = list(layers)
            scorer = detector(layers, banks, config["csrd"]["eta"])
            clean_score[key] = solve(scorer, clean_z, cp, batch)
            positive_score[key] = solve(scorer, {name: a[success] for name, a in adv_z.items()}, ap[success], batch)
            auroc, tpr = auc_tpr(clean_score[key], positive_score[key], target)
            rows.append(dict(candidate=key, layer_count=depth, dimension=depth * options["dimensions_per_layer"],
                             n_normal=len(cp), n_successful=int(success.sum()), auroc=auroc, roc_tpr=tpr))
        print(f"Scored {depth}-block validation candidates", flush=True)
    rows.sort(key=lambda r: (-r["roc_tpr"], -r["auroc"], r["candidate"]))
    write_csv(out / "validation_ranking.csv", rows)
    np.savez_compressed(out / "validation_clean_scores.npz", **clean_score)
    np.savez_compressed(out / "validation_successful_scores.npz", **positive_score)
    winners = {}
    for count in options["candidate_layer_counts"]:
        group = [r for r in rows if r["layer_count"] == count]
        winners[f"dev_tpr_{count}"] = group[0]["candidate"]
        if count == max(options["candidate_layer_counts"]):
            winners[f"dev_auc_{count}"] = min(group, key=lambda r: (-r["auroc"], -r["roc_tpr"], r["candidate"]))["candidate"]
    locked = {key: choices[choice] for key, choice in winners.items()}
    save_json(out / "locked_layers.json", {"selection": locked, "objective": "max validation TPR at FPR <= 5%, then AUROC",
                                           "additional_comparison": "max validation AUROC at fixed three blocks",
                                           "validation_ranking_sha256": sha256_file(out / "validation_ranking.csv")})

    # Sample original-image IDs once per replicate to keep clean and attacked scores paired.
    candidate_keys = [r["candidate"] for r in rows if r["layer_count"] == max(options["candidate_layer_counts"])]
    selected = np.flatnonzero(success)
    neg = np.stack([clean_score[key] for key in candidate_keys])
    pos = np.stack([positive_score[key] for key in candidate_keys])
    rng = np.random.default_rng(options["validation_seed"])
    frequency = dict.fromkeys(candidate_keys, 0)
    for _ in range(options["bootstrap_repeats"]):
        sample = rng.integers(len(cp), size=len(cp))
        positive_positions = np.searchsorted(selected, sample[success[sample]])
        top = int(np.floor(target * len(sample)))
        sampled = neg[:, sample]
        boundary = np.partition(sampled, len(sample) - top - 1, axis=1)[:, len(sample) - top - 1]
        rates = (pos[:, positive_positions] > boundary[:, None]).mean(1)
        # Candidate order is the original dev ranking, so exact bootstrap ties follow it.
        frequency[candidate_keys[int(np.argmax(rates))]] += 1
    save_json(out / "bootstrap_selection.json", frequency)
    return locked


def evaluate(view, data, manifest, config, locked, banks, fit, new_root, classifier, checkpoint, replay, out):
    target = config["evaluation"]["target_fpr"]
    batch, device = config["evaluation"]["batch_size"], choose_device(config["device"])
    thresholds = {}
    for name, group in locked.items():
        print(f"{name}: {' + '.join(group)}", flush=True)
    audit = read_json(replay / "audit.json")
    locked = {**locked, **{name: audit["new"]["layers"][name]
                          for name in ("legacy_two", "legacy_three", "automatic_gap_same_refs")}}
    fitted = {name: detector(layers, banks, config["csrd"]["eta"]) for name, layers in locked.items()}
    dataset = data["test"]
    y, ids = labels(dataset).numpy(), np.asarray(dataset.indices)
    clean_pred = np.load(new_root / MODEL / "clean_predictions.int64.npy")
    images = native_images(data["calibration"], np.arange(len(data["calibration"])))
    cal_z = get_embeddings(view, images, fit, device, batch)
    with torch.no_grad():
        cal_pred = torch.cat([view(x.to(device)).argmax(1).cpu() for x in images.split(batch)]).numpy()
    for name, score in fitted.items():
        thresholds[name] = calibrate_threshold(solve(score, cal_z, cal_pred, batch), target)
    archive_cal = load_arrays(replay / "new_calibration.npz")
    thresholds["current"] = calibrate_threshold(archive_cal["current"], target)
    save_json(out / "thresholds.json", thresholds)
    clean_z = get_embeddings(view, native_images(dataset, np.arange(len(y))), fit, device, batch)
    clean = {name: solve(det, clean_z, clean_pred, batch) for name, det in fitted.items()}
    original = load_arrays(replay / "new_clean.npz")
    np.testing.assert_array_equal(clean_pred, original["prediction"])
    for name in ("legacy_two", "legacy_three", "automatic_gap_same_refs"):
        same_scores(clean[name], original[name])
    clean["current"] = original["current"]
    np.savez_compressed(out / "test_clean_scores.npz", ids=ids, y=y, prediction=clean_pred, **clean)
    rows = []
    for attack, source in classifier["attacks"].items():
        images, pred, _, _ = read_cache(source, checkpoint, manifest, attack, y, ids, clean_pred)
        emb = get_embeddings(view, torch.from_numpy(images.copy()), fit, device, batch)
        attacked = {name: solve(det, emb, pred, batch) for name, det in fitted.items()}
        original = load_arrays(replay / f"new_new_{attack}.npz")
        np.testing.assert_array_equal(pred, original["prediction"])
        for name in ("legacy_two", "legacy_three", "automatic_gap_same_refs"):
            same_scores(attacked[name], original[name])
        attacked["current"] = original["current"]
        np.savez_compressed(out / f"test_{attack}_scores.npz", ids=ids, y=y, prediction=pred, **attacked)
        successful = (clean_pred == y) & (pred != y)
        for name, values in attacked.items():
            auc, tpr = auc_tpr(clean[name], values[successful], target)
            all_auc, _ = auc_tpr(clean[name], values, target)
            threshold = thresholds[name]["threshold"]
            rows.append(dict(attack=attack, detector=name, layers="+".join(locked.get(name, audit["new"]["layers"]["current"])),
                             n_normal=len(y), n_successful=int(successful.sum()), auroc=auc, roc_tpr=tpr,
                             auroc_all=all_auc, fixed_fpr=float((clean[name] > threshold).mean()),
                             fixed_tpr=float((values[successful] > threshold).mean())))
        write_csv(out / "test_metrics.csv", rows)
        print(f"Evaluated locked configurations on {attack}: {int(successful.sum())} successes", flush=True)


def run(config, out):
    options = config["layer_selection"]
    replay = resolve_path(options["replay_run"])
    if read_json(replay / "metadata.json")["status"] != "complete":
        raise ValueError("Expected an audited frozen replay")
    audit = read_json(replay / "audit.json")
    data, manifest = build_data(config)
    new_root = resolve_path(config["paths"]["output"])
    if manifest != read_json(new_root / "splits.json"):
        raise ValueError("Dataset or data split differs from the original benchmark")
    train, selection, calibration = [set(data[role].indices) for role in ("fit", "selection", "calibration")]
    if len(train | selection | calibration) != len(train) + len(selection) + len(calibration):
        raise ValueError("Normal fitting, development and calibration partitions overlap")
    classifier = read_json(new_root / "summary.json")[MODEL]
    candidate_spec = {**config["model"], "arch": config["training"]["models"][MODEL]["arch"],
                      "checkpoint": classifier["classifier"]["checkpoint"]}
    digest = sha256_file(resolve_path(candidate_spec["checkpoint"]))
    if digest != audit["new_checkpoint_sha256"]:
        raise ValueError("Model differs from the audited replay")
    benchmark = resolve_path(config["replay"]["current_detector_run"])
    fit_ids = np.asarray(read_json(benchmark / MODEL / "fit_splits.json")["reference"])
    mapping = {idx: p for p, idx in enumerate(fit_ids.tolist())}
    references = torch.tensor([[mapping[idx] for idx in row] for row in audit["new"]["reference_ids"]["legacy"]])
    if not set(fit_ids) <= train:
        raise ValueError("Reference fitting images are outside the training split")
    ref_images = torch.from_numpy(data["fit"].source.data[fit_ids]).permute(0, 3, 1, 2).contiguous().float().div_(255)
    device, batch = choose_device(config["device"]), config["evaluation"]["batch_size"]
    model, _ = load_classifier({"model": candidate_spec}, device)
    view = FeatureView(model, config["features"][MODEL]).eval()
    blocks = config["features"][MODEL]["blocks"]
    values = capture(view, ref_images, blocks, device, batch)
    fit = {name: fit_transform(x, options["dimensions_per_layer"]) for name, x in values.items()}
    banks = {name: transform(values[name], fit[name])[references] for name in fit}
    del ref_images, values
    save_json(out / "input_binding.json", {"checkpoint_sha256": digest, "replay": str(replay),
                                          "split_sha256": sha256_file(new_root / "splits.json"),
                                          "reference_fit_indices": fit_ids.tolist(), "validation_split": "selection",
                                          "threshold_split": "calibration", "evaluation_split": "official test"})
    locked = search(view, model, data, config, banks, fit, out)
    evaluate(view, data, manifest, config, locked, banks, fit, new_root, classifier, digest, replay, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/cifar10/csrd_validation_layer_selection.yaml")
    config = load_config(parser.parse_args().config)
    out = create_run(config, "cifar10-csrd-validation-selection")
    print(f"RUN_DIR={out}", flush=True)
    torch.set_num_threads(config["cpu_threads"])
    try:
        with threadpool_limits(limits=config["cpu_threads"]):
            run(config, out)
    except BaseException as error:
        finish_run(out, "failed", error=str(error))
        raise
    finish_run(out, "complete")


if __name__ == "__main__":
    main()
