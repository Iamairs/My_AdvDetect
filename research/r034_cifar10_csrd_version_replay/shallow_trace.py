"""Trace local feature changes and intervene on pooling in frozen CIFAR-10 ResNet18."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from advdetect.datasets.cifar import build_data
from advdetect.models import load_classifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import fit_transform, transform
from research.r034_cifar10_csrd_version_replay.mechanism import load_arrays, same_scores, solve
from research.r034_cifar10_csrd_version_replay.run import GapScore, MODEL, SHARED_ATTACKS
from scripts.studies.cifar100.compare_imagenet_transfer import auc_tpr
from scripts.studies.cifar100.evaluate_detectors import FeatureView, labels, native_images, read_cache, read_json, write_csv


TAPS = ("conv1", "bn1", "relu", "layer1.0.conv1", "layer1.0.bn1", "layer1.0.conv2", "layer1.0.bn2", "layer1.0",
        "layer1.1", "layer2.1", "layer3.1", "layer4.1")


def select_images(images, ids):
    if torch.is_tensor(images):
        return images[ids].detach()
    return torch.from_numpy(images[ids].copy())


def trace_maps(view, images):
    maps, handles = {}, []

    def hook(name):
        def store(_module, _input, result):
            # The next operation applies in-place ReLU to the stem BN output.
            maps[name] = result.clone() if name.endswith("bn1") else result
        return store

    try:
        for name in TAPS:
            handles.append(view.backbone_modules[name].register_forward_hook(hook(name)))
        view(images)
    finally:
        for handle in handles:
            handle.remove()
    return maps


def add_scales(view, x, device, batch):
    moments, seen = {}, 0
    for group in x.split(batch):
        maps = trace_maps(view, group.to(device))
        seen += len(group)
        for name, act in maps.items():
            total = torch.stack((act.mean((2, 3)).sum(0), act.square().mean((2, 3)).sum(0))).cpu().double()
            moments[name] = moments.get(name, 0) + total
    return {name: (moment[1] / seen - (moment[0] / seen).square()).clamp_min(1e-8).sqrt().to(device=device,
                                                                                                  dtype=torch.float32)
            for name, moment in moments.items()}


def trace_pairs(view, original, attacked, scales, device, batch):
    detailed = {}
    for clean, adv in zip(original.split(batch), attacked.split(batch), strict=True):
        before = trace_maps(view, clean.to(device))
        after = trace_maps(view, adv.to(device))
        changes = {name: after[name] - before[name] for name in TAPS}
        values = {}
        for name, delta in changes.items():
            z = delta / scales[name][None, :, None, None]
            spatial_power = z.square().mean((1, 2, 3))
            global_power = z.mean((2, 3)).square().mean(1)
            values[f"{name}_local"] = spatial_power
            values[f"{name}_gap"] = global_power
            values[f"{name}_gap_share"] = global_power / spatial_power.clamp_min(1e-12)
        scale = scales["layer1.0"][None, :, None, None]
        identity, residual = changes["relu"] / scale, changes["layer1.0.bn2"] / scale
        pre_clean = before["relu"] + before["layer1.0.bn2"]
        pre_adv = after["relu"] + after["layer1.0.bn2"]
        torch.testing.assert_close(pre_clean.relu(), before["layer1.0"], rtol=0, atol=0)
        torch.testing.assert_close(pre_adv.relu(), after["layer1.0"], rtol=0, atol=0)
        dims = (1, 2, 3)
        values["block_identity_power"] = identity.square().mean(dims)
        values["block_residual_power"] = residual.square().mean(dims)
        values["block_cross_term"] = (2 * identity * residual).mean(dims)
        values["block_pre_relu_power"] = (identity + residual).square().mean(dims)
        values["block_gates_changed"] = ((pre_clean > 0) != (pre_adv > 0)).float().mean(dims)
        # Retain one branch's perturbation at a time before the actual ReLU.
        for name, x in (("identity_only", after["relu"] + before["layer1.0.bn2"]),
                        ("residual_only", before["relu"] + after["layer1.0.bn2"])):
            change = (x.relu() - before["layer1.0"]) / scale
            values[f"block_{name}_local"] = change.square().mean(dims)
            values[f"block_{name}_gap"] = change.mean((2, 3)).square().mean(1)
        for name, value in values.items():
            detailed.setdefault(name, []).append(value.cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in detailed.items()}


def summaries(maps, grid, block, stages):
    group = maps[block]
    small = F.adaptive_avg_pool2d(group, 2).flatten(2)
    return {
        "shallow_gap": F.adaptive_avg_pool2d(group, 1).flatten(1).cpu(),
        "shallow_grid2": small.flatten(1).cpu(),
        "shallow_grid4": F.adaptive_avg_pool2d(group, grid).flatten(1).cpu(),
        "shallow_spatial": (small - small.mean(2, keepdim=True)).flatten(1).cpu(),
        **{layer: F.adaptive_avg_pool2d(maps[layer], 1).flatten(1).cpu() for layer in stages},
    }


def capture_summaries(view, images, grid, block, stages, device, batch):
    parts = {}
    for batch_x in images.split(batch):
        _, maps = view.capture(batch_x.to(device), [block, *stages])
        for name, vectors in summaries(maps, grid, block, stages).items():
            parts.setdefault(name, []).append(vectors)
    return {name: torch.cat(chunks) for name, chunks in parts.items()}


def pool_ablation(view, train, originals, attacks, predictions, y, bank_ids, config, replay):
    settings, eval_config = config["trace"], config["evaluation"]
    batch, device = eval_config["batch_size"], choose_device(config["device"])
    stage2, mid, last = config["replay"]["legacy_layers"]
    block = replay["layers"]["current"][0]
    stages = [stage2, mid, last]
    grid = settings["spatial_grid"]
    variants = dict(legacy_shallow=[("shallow_gap", 32)],
                    spatial_grid2=[("shallow_grid2", 32)], spatial_grid4=[("shallow_grid4", 32)],
                    gap24_spatial8=[("shallow_gap", 24), ("shallow_spatial", 8)],
                    legacy_stage2=[(stage2, 32)])
    reference_features = capture_summaries(view, train, grid, block, stages, device, batch)
    specs = sorted({spec for parts in variants.values() for spec in parts} | {(mid, 32), (last, 32)})
    transforms = {(name, dim): fit_transform(reference_features[name], dim) for name, dim in specs}

    def embed(raw):
        return {spec: transform(raw[spec[0]], config).double() for spec, config in transforms.items()}

    embedded = embed(reference_features)
    detectors = {}
    for variant, units in variants.items():
        keys = [*units, (mid, 32), (last, 32)]
        detectors[variant] = GapScore(keys, [], [embedded[spec][bank_ids] for spec in keys], config["csrd"]["eta"])
    clean = embed(capture_summaries(view, originals, grid, block, stages, device, batch))
    clean_pred = predictions["clean"]
    base = clean_pred == y
    clean_scores = {name: solve(detector, clean, clean_pred, batch) for name, detector in detectors.items()}
    rows, stored = [], {}
    for attack, x in attacks.items():
        adv = embed(capture_summaries(view, select_images(x, np.arange(len(y))), grid, block, stages, device, batch))
        pred = predictions[attack]
        successful = base & (pred != y)
        stored[attack] = {}
        for name, detector in detectors.items():
            clean_score, adv_score = clean_scores[name], solve(detector, adv, pred, batch)
            auc, tpr = auc_tpr(clean_score, adv_score[successful], eval_config["target_fpr"])
            rows.append(dict(attack=attack, detector=name, n_normal=len(y), n_successful=int(successful.sum()),
                             auroc=auc, roc_tpr=tpr, normal_q95=float(np.quantile(clean_score, .95)),
                             attack_median=float(np.median(adv_score[successful]))))
            stored[attack][name] = adv_score
        print(f"Replayed alternative pooling on {attack}", flush=True)
    return rows, clean_scores, stored


@torch.no_grad()
def run(config, out):
    trace = config["trace"]
    paths = config["mechanism"]
    previous = resolve_path(paths["replay_run"])
    mechanism = resolve_path(trace["mechanism_run"])
    tap_run = resolve_path(paths["tap_run"])
    audit = read_json(previous / "audit.json")
    if any(read_json(path / "metadata.json")["status"] != "complete" for path in (previous, mechanism, tap_run)):
        raise ValueError("Expected completed score diagnostics")
    current = resolve_path(config["paths"]["output"])
    history = resolve_path(config["replay"]["historical_run"])
    data, split = build_data(config)
    if read_json(current / "splits.json") != split:
        raise ValueError("CIFAR-10 split or data fingerprint changed")
    all_ids, y = np.asarray(data["test"].indices), labels(data["test"]).numpy()
    originals = native_images(data["test"], np.arange(len(y)))
    summary = read_json(current / "summary.json")[MODEL]
    models = {"old": load_config(history / "config.yaml")["model"],
              "new": {**config["model"], "arch": config["training"]["models"][MODEL]["arch"],
                      "checkpoint": summary["classifier"]["checkpoint"]}}
    for weight, spec in models.items():
        if sha256_file(resolve_path(spec["checkpoint"])) != audit[f"{weight}_checkpoint_sha256"]:
            raise ValueError(f"{weight} classifier identity changed")
    binding = read_json(resolve_path(config["replay"]["current_detector_run"]) / MODEL / "fit_splits.json")
    training_ids = np.asarray(binding["reference"])
    train = torch.from_numpy(data["fit"].source.data[training_ids]).permute(0, 3, 1, 2).contiguous().float().div_(255)
    lookup = {sample_id: local for local, sample_id in enumerate(training_ids)}
    bank_ids = torch.tensor([[lookup[i] for i in row] for row in audit["new"]["reference_ids"]["legacy"]])
    clean_pred = np.load(current / MODEL / "clean_predictions.int64.npy")
    prepared, predictions, matches = {}, {"clean": clean_pred}, {}
    for name in SHARED_ATTACKS:
        prepared["new", name], predictions[name], _, _ = read_cache(
            summary["attacks"][name], audit["new_checkpoint_sha256"], split, name, y, all_ids, clean_pred)
        original_path = history / name / "evaluation.pt"
        if sha256_file(original_path) != audit["cache"][f"old/{name}"]["sha256"]:
            raise ValueError("Historical cache file changed")
        cached = torch.load(original_path, map_location="cpu", weights_only=True, mmap=True)
        np.testing.assert_array_equal(cached["ids"].numpy(), all_ids)
        prepared["old", name] = cached["adversarial"]
        matches[name] = load_arrays(mechanism / f"new_new_{name}.npz")["ids"]
    device, block_batch = choose_device(config["device"]), trace["trace_batch"]
    rows = []
    for weight, spec in models.items():
        model, _ = load_classifier({"model": spec}, device)
        view = FeatureView(model, config["features"][MODEL]).eval()
        scales = add_scales(view, train[:trace["scale_fit_samples"]], device, block_batch)
        for (source, attack), images in prepared.items():
            ids = matches[attack]
            traced = trace_pairs(view, originals[ids], select_images(images, ids), scales, device, block_batch)
            np.savez_compressed(out / f"trace_{weight}_{source}_{attack}.npz", ids=ids, **traced)
            rows.extend(dict(weight=weight, cache=source, attack=attack, metric=key,
                             median=float(np.median(value)), mean=float(value.mean()))
                        for key, value in traced.items())
            print(f"Traced {weight}/{source}/{attack}: {len(ids)} paired test images", flush=True)
        if weight == "new" and not trace.get("trace_only"):
            new_caches = {attack: prepared["new", attack] for attack in SHARED_ATTACKS}
            table, normal, scores = pool_ablation(view, train, originals, new_caches, predictions, y, bank_ids,
                                                   config, audit["new"])
            for role, stored in (("clean", normal), *scores.items()):
                reference = load_arrays(tap_run / ("new_clean.npz" if role == "clean" else f"new_new_{role}.npz"))
                same_scores(stored["legacy_shallow"], reference["shallow_tap_only"])
                same_scores(stored["legacy_stage2"], reference["legacy_three"])
                np.savez_compressed(out / f"pool_{role}.npz", **stored)
            write_csv(out / "pooling.csv", table)
        write_csv(out / "feature_trace.csv", rows)
    save_json(out / "audit.json", {"same_sample_counts": {key: len(value) for key, value in matches.items()},
                                  "scale_fit_count": trace["scale_fit_samples"], "detector_fit_count": len(training_ids),
                                  "baseline_scores_reproduced": not trace.get("trace_only", False)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/cifar10/csrd_shallow_trace.yaml")
    parser.add_argument("--trace-only", action="store_true", help="Run the activation interventions without refitting CSRD")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.trace_only:
        config["trace"]["trace_only"] = True
    out = create_run(config, "cifar10-csrd-shallow-trace")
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
