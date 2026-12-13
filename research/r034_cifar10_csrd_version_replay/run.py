"""Replay CIFAR-10 CSRD variants on frozen predictions and cached images."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import build_data
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform
from research.r020_csrd_configuration.fast_qp import CertifiedSimplexQP
from scripts.studies.cifar100.compare_imagenet_transfer import auc_tpr
from scripts.studies.cifar100.evaluate_detectors import (
    FeatureView, SpatialCSRD, labels, native_images, read_cache, read_json, write_csv,
)


MODEL = "resnet18"
SHARED_ATTACKS = ("pgd", "autoattack")
HISTORIC_VARIANTS = {"legacy_two": "gap1_pca32_L24_shared", "legacy_three": "gap1_pca32_L234_shared"}


class GapScore:
    def __init__(self, layers, transforms, bank_layers, eta):
        self.layers, self.transforms = layers, transforms
        self.bank = torch.cat(bank_layers, dim=2).double()
        width = self.bank.shape[-1]
        self.gram = self.bank @ self.bank.transpose(1, 2) / width
        self.gram += eta * torch.eye(self.bank.shape[1], dtype=self.gram.dtype)
        self.solver = CertifiedSimplexQP(self.gram)
        self.max_gap = 0.

    def score(self, _images, prediction, maps):
        vectors = [transform(gap(maps[layer]), t) for layer, t in zip(self.layers, self.transforms, strict=True)]
        points = torch.cat(vectors, dim=1).double()
        linear = (self.bank[prediction] @ points.unsqueeze(2)).squeeze(2) / points.shape[1]
        value, _, gap_value, _ = self.solver.value(self.gram[prediction], linear, points.square().mean(1), prediction)
        self.max_gap = max(self.max_gap, float(gap_value.max()))
        if not torch.isfinite(value).all() or not torch.isfinite(gap_value).all() or self.max_gap > 1e-5:
            raise ValueError("Uncertified QP for the GAP-only CSRD")
        return value.numpy()


def gap(maps):
    return torch.nn.functional.adaptive_avg_pool2d(maps, 1).flatten(1).cpu()


def gap_detectors(view, images, y, current, config, device, batch):
    legacy = config["replay"]["legacy_layers"]
    layers = list(dict.fromkeys([*legacy, *current.layers]))
    observations = {layer: [] for layer in layers}
    for x in images.split(batch):
        _, maps = view.capture(x.to(device), layers)
        for layer in layers:
            observations[layer].append(gap(maps[layer]))
    transforms, points = {}, {}
    for layer, parts in observations.items():
        features = torch.cat(parts)
        transforms[layer] = fit_transform(features, config["replay"]["legacy_pca_dimensions"])
        points[layer] = transform(features, transforms[layer])
    geometry = torch.cat([points[layer] for layer in legacy], dim=1)
    identities = []
    for label in sorted(y.unique().tolist()):
        candidates = torch.where(y == label)[0]
        identities.append(candidates[choose_medoids(geometry[candidates], config["csrd"]["references_per_class"],
                                                    config["seed"] + label)])
    ids = torch.stack(identities)
    variants = {"legacy_two": [legacy[0], legacy[-1]], "legacy_three": legacy,
                "automatic_gap_same_refs": current.layers}
    if config["replay"].get("tap_ablation"):
        variants.update(shallow_tap_only=[current.layers[0], legacy[1], legacy[2]],
                        middle_tap_only=[legacy[0], current.layers[1], legacy[2]])
    detectors = {name: GapScore(group, [transforms[layer] for layer in group],
                                [points[layer][ids] for layer in group], config["csrd"]["eta"])
                 for name, group in variants.items()}
    return detectors, ids


def historic_detectors(path, layers):
    state = torch.load(path, map_location="cpu", weights_only=True)["state"]
    settings = state["config"]
    rep = state["representations"]["gap1_pca32"]
    if rep["grid"] != 1 or [t["components"].shape[1] for t in rep["transforms"]] != [32, 32, 32]:
        raise ValueError("Unexpected original CSRD feature specification")
    detectors = {}
    for name, indices in (("archive_two", [0, 2]), ("archive_three", [0, 1, 2])):
        detectors[name] = GapScore([layers[i] for i in indices], [rep["transforms"][i] for i in indices],
                                   [rep["banks"]["shared"][i] for i in indices], settings.get("eta", .001))
    return detectors


@torch.inference_mode()
def score(view, detectors, images, device, batch, title, expected=None):
    layers = list(dict.fromkeys(layer for detector in detectors.values() for layer in detector.layers))
    parts = {name: [] for name in detectors}
    predictions, differences = [], []
    for start in range(0, len(images), batch):
        end = min(start + batch, len(images))
        x = images[start:end]
        if not torch.is_tensor(x):
            x = torch.from_numpy(x.copy())
        x = x.to(device)
        logits, maps = view.capture(x, layers)
        forecast = logits.argmax(1).cpu()
        if expected is not None:
            stored = torch.as_tensor(expected[start:end])
            changed = forecast != stored
            for index in torch.where(changed)[0].tolist():
                margin = float(logits[index].max() - logits[index, stored[index]])
                if margin > 1e-4:
                    raise ValueError(f"{title}: archived prediction mismatch at {start + index}, margin={margin}")
                differences.append([start + index, margin])
            forecast = stored
        predictions.append(forecast.numpy())
        for name, detector in detectors.items():
            parts[name].append(detector.score(x, forecast, maps))
        if end == len(images) or end // batch % 32 == 0:
            print(f"{title}: {end}/{len(images)}", flush=True)
    return {**{name: np.concatenate(p) for name, p in parts.items()},
            "prediction": np.concatenate(predictions)}, differences


def check_historical_cache(root, attack, y, clean, epsilon, batch):
    path = root / attack / "evaluation.pt"
    item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    np.testing.assert_array_equal(item["ids"].numpy(), np.arange(len(y)))
    np.testing.assert_array_equal(item["labels"].numpy(), y)
    pictures = item["adversarial"]
    if pictures.dtype != torch.float32 or pictures.shape != clean.shape:
        raise ValueError(f"Incompatible historical {attack} image tensor")
    worst = 0.
    for start in range(0, len(y), batch):
        x = pictures[start:start + batch]
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError(f"Out-of-range pixels in historical {attack}")
        worst = max(worst, float((x - clean[start:start + batch]).abs().max()))
    if worst > epsilon + 1e-6:
        raise ValueError(f"Historical {attack} cache exceeds budget: {worst}")
    return item, {"path": str(path), "sha256": sha256_file(path), "max_linf": worst, "rows": len(y)}


def compare_rows(weight, cache, attack, clean, changed, calibration, y, target):
    correct, successful = clean["prediction"] == y, (clean["prediction"] == y) & (changed["prediction"] != y)
    rows = []
    for name, cal in calibration.items():
        normal, adv = clean[name], changed[name]
        all_normal_auc, tpr = auc_tpr(normal, adv[successful], target)
        correct_auc, correct_tpr = auc_tpr(normal[correct], adv[successful], target)
        all_outputs_auc, _ = auc_tpr(normal, adv, target)
        rows.append(dict(weight=weight, cache=cache, attack=attack, method=name, normal_count=len(normal),
                         correct_count=int(correct.sum()), successful_count=int(successful.sum()),
                         auroc=all_normal_auc, roc_tpr_5pct=tpr, correct_only_auroc=correct_auc,
                         correct_only_roc_tpr_5pct=correct_tpr, all_outputs_auroc=all_outputs_auc,
                         threshold=cal["threshold"], fixed_fpr=float((normal > cal["threshold"]).mean()),
                         fixed_tpr=float((adv[successful] > cal["threshold"]).mean()) if successful.any() else None))
    return rows


def save_scores(out, weight, role, data):
    np.savez_compressed(out / f"{weight}_{role}.npz", **data)


def evaluate_weight(config, out, data, weight, spec, caches, reference_ids, expected_clean, audit):
    batch = config["evaluation"]["batch_size"]
    device = choose_device(config["device"])
    target = config["evaluation"]["target_fpr"]
    model, _ = load_classifier({"model": spec}, device)
    features = config["features"][MODEL]
    view = FeatureView(model, features).eval()
    official = data["fit"].source
    images = torch.from_numpy(official.data[reference_ids]).permute(0, 3, 1, 2).contiguous().float().div_(255)
    y = torch.as_tensor(np.asarray(official.targets)[reference_ids])
    with torch.no_grad():
        current = SpatialCSRD(view, images, y, features["blocks"], config["csrd"], config["seed"], device, batch)
        detectors, identities = gap_detectors(view, images, y, current, config, device, batch)
    detectors["current"] = current
    del images
    archive = {}
    if weight == "old":
        archive = historic_detectors(resolve_path(config["replay"]["historical_family"]), config["replay"]["legacy_layers"])
        detectors.update(archive)
    snapshot = audit.setdefault(weight, {})
    snapshot["reference_ids"] = {"legacy": reference_ids[identities.numpy()].tolist(),
                                 "current": reference_ids[current.ids.numpy()].tolist()}
    snapshot["layers"] = {name: detector.layers for name, detector in detectors.items()}

    cal_subset = data["calibration"]
    cal, _ = score(view, detectors, native_images(cal_subset, np.arange(len(cal_subset))), device, batch,
                   f"{weight}/calibration")
    thresholds = {name: calibrate_threshold(cal[name], target) for name in detectors}
    if archive:
        saved = read_json(resolve_path(config["replay"]["historical_splits"]))
        reserved = saved["splits"]["final_calibration_reserved"]["indices"]
        x = torch.from_numpy(official.data[reserved]).permute(0, 3, 1, 2).contiguous().float().div_(255)
        historical_cal, _ = score(view, archive, x, device, batch, "old/archived calibration")
        thresholds.update({name: calibrate_threshold(historical_cal[name], target) for name in archive})
        save_scores(out, weight, "archived_calibration", historical_cal)
    save_scores(out, weight, "calibration", cal)
    save_json(out / f"{weight}_thresholds.json", thresholds)

    clean_images = native_images(data["test"], np.arange(len(data["test"])))
    clean, differences = score(view, detectors, clean_images, device, batch, f"{weight}/clean", expected_clean)
    snapshot["clean_near_ties"] = differences
    save_scores(out, weight, "clean", clean)
    del clean_images
    truth = labels(data["test"]).numpy()
    rows = []
    for (origin, attack), (pictures, predictions) in caches.items():
        active = detectors if origin == "old" else {name: detector for name, detector in detectors.items() if name not in archive}
        changed, differences = score(view, active, pictures, device, batch, f"{weight}/{origin}/{attack}",
                                     predictions if origin == weight else None)
        snapshot[f"{origin}_{attack}_near_ties"] = differences
        save_scores(out, weight, f"{origin}_{attack}", changed)
        rows.extend(compare_rows(weight, origin, attack, clean, changed, {name: thresholds[name] for name in active},
                                 truth, target))
    snapshot["gap"] = {name: (detector.audit["max_qp_gap"] if name == "current" else detector.max_gap)
                       for name, detector in detectors.items()}
    return rows


def check_current(directory, out, audit):
    # Use the archived scoring batch, reference IDs and prediction classes as an independent check.
    ref_run = directory / MODEL
    differences = {}
    for archive_role, score_role in [("clean", "new_clean"), *((x, f"new_new_{x}") for x in ("fgsm", *SHARED_ATTACKS))]:
        with np.load(ref_run / f"{archive_role}_scores.npz") as original, np.load(out / f"{score_role}.npz") as replay:
            np.testing.assert_array_equal(original["prediction"], replay["prediction"])
            np.testing.assert_allclose(original["CSRD"], replay["current"], rtol=2e-5, atol=2e-5)
            differences[archive_role] = float(np.max(np.abs(original["CSRD"] - replay["current"])))
    audit["current_score_replay_max_abs"] = differences


def check_archived(out, old_run, rows, cases, audit):
    archived = read_json(old_run / "summary.json")["attack_results"]
    comparison = {}
    for attack, name in product(SHARED_ATTACKS, HISTORIC_VARIANTS):
        method = name.replace("legacy_", "archive_")
        with np.load(out / f"old_old_{attack}.npz") as result:
            original = cases[attack]["scores"][HISTORIC_VARIANTS[name]].numpy()
            difference = float(np.max(np.abs(original - result[method])))
        row = next(r for r in rows if (r["weight"], r["cache"], r["attack"], r["method"]) == ("old", "old", attack, method))
        source = archived[attack][HISTORIC_VARIANTS[name]]
        np.testing.assert_allclose(row["correct_only_auroc"], source["paper_protocol_auroc"], atol=5e-5, rtol=0)
        comparison[f"{attack}/{name}"] = {"max_score_difference": difference,
                                          "archived_auroc": source["paper_protocol_auroc"],
                                          "replay_auroc": row["correct_only_auroc"]}
    audit["historical_score_replay"] = comparison


def matched_rows(out, y, target):
    methods = ("legacy_two", "legacy_three", "automatic_gap_same_refs", "current")
    cases = list(product(("new", "old"), repeat=2))
    result = []
    for attack in SHARED_ATTACKS:
        clean, changed = {}, {}
        correct = np.ones(len(y), dtype=bool)
        for weight in ("new", "old"):
            with np.load(out / f"{weight}_clean.npz") as archive:
                clean[weight] = dict(archive)
            correct &= clean[weight]["prediction"] == y
        success = correct.copy()
        for weight, source in cases:
            with np.load(out / f"{weight}_{source}_{attack}.npz") as archive:
                changed[weight, source] = dict(archive)
            success &= changed[weight, source]["prediction"] != y
        for (weight, source), method in product(cases, methods):
            auc, tpr = auc_tpr(clean[weight][method][correct], changed[weight, source][method][success], target)
            result.append(dict(weight=weight, cache=source, attack=attack, method=method,
                               normal_count=int(correct.sum()), successful_count=int(success.sum()), auroc=auc, roc_tpr_5pct=tpr))
    return result


def run(config, out):
    replay = config["replay"]
    benchmark = resolve_path(replay["current_detector_run"])
    new_root, old_root = resolve_path(config["paths"]["output"]), resolve_path(replay["historical_run"])
    data, manifest = build_data(config)
    inputs = read_json(benchmark / "inputs.json")
    for field in ("splits", "summary"):
        if sha256_file(new_root / f"{field}.json") != inputs[f"{field}_sha256"]:
            raise ValueError(f"Current benchmark input changed: {field}")
    if manifest != read_json(new_root / "splits.json"):
        raise ValueError("CIFAR-10 dataset or split changed")
    summary = read_json(new_root / "summary.json")[MODEL]
    reference_ids = np.asarray(read_json(benchmark / MODEL / "fit_splits.json")["reference"])
    split_sets = {name: set(part.indices) for name, part in data.items() if name != "test"}
    if (not set(reference_ids) <= split_sets["fit"] or len(set(reference_ids)) != len(reference_ids)
            or sum(map(len, split_sets.values())) != len(set.union(*split_sets.values()))):
        raise ValueError("Invalid or overlapping normal fitting and calibration splits")
    test_ids, y = np.asarray(data["test"].indices), labels(data["test"]).numpy()
    new_clean = np.load(new_root / MODEL / "clean_predictions.int64.npy")
    new_spec = {**config["model"], "arch": config["training"]["models"][MODEL]["arch"],
                "checkpoint": summary["classifier"]["checkpoint"]}
    digest = sha256_file(Path(new_spec["checkpoint"]))
    if digest != summary["classifier"]["checkpoint_sha256"]:
        raise ValueError("Current checkpoint changed")
    new_caches = {}
    audit = {"new_checkpoint_sha256": digest, "split_manifest": manifest["splits"]["test"], "cache": {}}
    for attack, item in summary["attacks"].items():
        pictures, predictions, path, _ = read_cache(item, digest, manifest, attack, y, test_ids, new_clean)
        new_caches["new", attack] = pictures, predictions
        audit["cache"][f"new/{attack}"] = {"path": path, "rows": len(pictures)}
    rows = evaluate_weight(config, out, data, "new", new_spec, new_caches, reference_ids, new_clean, audit)
    write_csv(out / "new_weight_metrics.csv", rows)
    check_current(benchmark, out, audit)
    historical = read_json(old_root / "summary.json")["attack_results"]
    drops = {f"{r['attack']}/{r['method']}": historical[r["attack"]][HISTORIC_VARIANTS[r["method"]]]["paper_protocol_auroc"]
             - r["correct_only_auroc"] for r in rows if r["method"] in HISTORIC_VARIANTS and r["attack"] in SHARED_ATTACKS}
    audit["historical_auroc_minus_new"] = drops
    save_json(out / "audit.json", audit)
    print(f"New-weight versus historical AUROC drops: {drops}", flush=True)
    if replay.get("tap_ablation") or max(drops.values()) < replay["material_auroc_drop"]:
        write_csv(out / "metrics.csv", rows)
        return

    old_config = load_config(old_root / "config.yaml")
    old_spec = old_config["model"]
    provenance = read_json(old_root / "provenance.json")
    old_digest = sha256_file(resolve_path(old_spec["checkpoint"]))
    if (old_digest != provenance["classifier_checkpoint_sha256"]
            or manifest["data_sha256"] != {part: provenance[f"{part}_data_sha256"] for part in ("train", "test")}):
        raise ValueError("Historical weight or dataset does not match the original run")
    audit["old_checkpoint_sha256"] = old_digest
    old_cases, old_caches = {}, {}
    originals = native_images(data["test"], np.arange(len(y)))
    for attack in SHARED_ATTACKS:
        old_cases[attack], audit["cache"][f"old/{attack}"] = check_historical_cache(
            old_root, attack, y, originals, config["attacks"][attack]["epsilon"], config["evaluation"]["batch_size"])
        old_caches["old", attack] = old_cases[attack]["adversarial"], old_cases[attack]["predictions"].numpy()
    del originals
    common_new = {key: item for key, item in new_caches.items() if key[1] in SHARED_ATTACKS}
    rows.extend(evaluate_weight(config, out, data, "new", new_spec, old_caches, reference_ids, new_clean, audit))
    rows.extend(evaluate_weight(config, out, data, "old", old_spec, {**old_caches, **common_new}, reference_ids, None, audit))
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "common_success.csv", matched_rows(out, y, config["evaluation"]["target_fpr"]))
    check_archived(out, old_root, rows, old_cases, audit)
    save_json(out / "audit.json", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/cifar10/csrd_version_replay.yaml")
    parser.add_argument("--tap-ablation", action="store_true", help="Replay one changed tap at a time on the new classifier")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.tap_ablation:
        config["replay"]["tap_ablation"] = True
    out = create_run(config, "cifar10-csrd-version-replay")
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
