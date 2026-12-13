"""Decompose CSRD case by case with fixed detector reference classes."""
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

from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from research.r002_shared_reference.detector import fit_transform, transform
from research.r034_cifar10_csrd_version_replay.run import GapScore, MODEL, SHARED_ATTACKS, gap, check_historical_cache
from scripts.studies.cifar100.compare_imagenet_transfer import auc_tpr
from scripts.studies.cifar100.evaluate_detectors import FeatureView, build_data, labels, native_images, read_cache, read_json, write_csv
from advdetect.models import load_classifier
from advdetect.utils.config import load_config, resolve_path


VERSIONS = ("old", "new")
SCORESETS = ("legacy_two", "legacy_three", "shallow_tap_only", "middle_tap_only", "automatic_gap_same_refs")


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


@torch.inference_mode()
def capture(view, images, taps, device, batch):
    stored = []
    for x in images.split(batch):
        _, maps = view.capture(x.to(device), taps)
        stored.append({name: gap(maps[name]) for name in taps})
    return {name: torch.cat([part[name] for part in stored]) for name in taps}


def solve(detector, features, classes, batch):
    parts = []
    for start in range(0, len(classes), batch):
        group = slice(start, start + batch)
        predicted = torch.as_tensor(classes[group], dtype=torch.long)
        points = torch.cat([features[layer][group] for layer in detector.layers], dim=1)
        linear = (detector.bank[predicted] @ points.unsqueeze(2)).squeeze(2) / points.shape[1]
        value, _, certificate, _ = detector.solver.value(detector.gram[predicted], linear, points.square().mean(1), predicted)
        if not torch.isfinite(certificate).all() or float(certificate.max()) > 1e-5:
            raise ValueError(f"Invalid QP certificate for {detector.layers}")
        parts.append(value.numpy())
    return np.concatenate(parts)


def scores(detectors, features, classes, batch):
    result = {name: solve(detector, features, classes, batch) for name, detector in detectors.items()}
    for name in SCORESETS:
        independent = np.mean([result[layer] for layer in detectors[name].layers], axis=0)
        gap_value = result[name] - independent
        if np.min(gap_value) < -1e-7:
            raise ValueError(f"Shared optimum lower than independent optimum: {name}")
        result[f"{name}_I"] = independent
        result[f"{name}_G"] = gap_value
    return result


def fit_detectors(view, data, config, replay_audit, weight, reference_ids, device, batch):
    stage2, stage3, last = config["replay"]["legacy_layers"]
    first, mid, auto_last = replay_audit[weight]["layers"]["current"]
    if last != auto_last:
        raise ValueError("Expected the same last block in the legacy and automatic configurations")
    groups = dict(legacy_two=[stage2, last], legacy_three=[stage2, stage3, last],
                  shallow_tap_only=[first, stage3, last], middle_tap_only=[stage2, mid, last],
                  automatic_gap_same_refs=[first, mid, last])
    taps = list(dict.fromkeys(layer for group in groups.values() for layer in group))
    indexed = data["fit"].source.data
    images = torch.from_numpy(indexed[reference_ids]).permute(0, 3, 1, 2).contiguous().float().div_(255)
    features = capture(view, images, taps, device, batch)
    transforms = {layer: fit_transform(features[layer], config["replay"]["legacy_pca_dimensions"]) for layer in taps}
    order = {sample_id: j for j, sample_id in enumerate(reference_ids.tolist())}
    embeddings = {layer: transform(features[layer], transforms[layer]) for layer in taps}

    def identities(source):
        return torch.tensor([[order[sample_id] for sample_id in row]
                             for row in replay_audit[source]["reference_ids"]["legacy"]])

    indices = identities(weight)
    banks = {layer: embeddings[layer][indices] for layer in taps}
    groups.update({layer: [layer] for layer in taps})
    detectors = {name: GapScore(layers, [transforms[layer] for layer in layers],
                                [banks[layer] for layer in layers], config["csrd"]["eta"])
                 for name, layers in groups.items()}
    alternate_ids = identities("old" if weight == "new" else "new")
    pair = groups["legacy_two"]
    detectors["legacy_two_swap_ids"] = GapScore(pair, [transforms[layer] for layer in pair],
                                               [embeddings[layer][alternate_ids] for layer in pair],
                                               config["csrd"]["eta"])
    return transforms, detectors


def projected(view, images, transforms, device, batch):
    raw = capture(view, images, transforms.keys(), device, batch)
    return {name: transform(values, transforms[name]).double() for name, values in raw.items()}


def same_scores(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)


def median(x):
    return float(np.median(x)) if len(x) else None


@torch.no_grad()
def evaluate(config, out):
    settings = config["mechanism"]
    replay, tap_run = (resolve_path(settings[key]) for key in ("replay_run", "tap_run"))
    checked = read_json(replay / "audit.json")
    if any(read_json(path / "metadata.json")["status"] != "complete" for path in (replay, tap_run)):
        raise ValueError("Expected two completed replay studies")
    new_root = resolve_path(config["paths"]["output"])
    history = resolve_path(config["replay"]["historical_run"])
    data, manifest = build_data(config)
    if manifest != read_json(new_root / "splits.json"):
        raise ValueError("Dataset or split changed since the benchmark")
    truth, ids = labels(data["test"]).numpy(), np.asarray(data["test"].indices)
    basis = read_json(resolve_path(config["replay"]["current_detector_run"]) / MODEL / "fit_splits.json")
    reference = np.asarray(basis["reference"])
    summary = read_json(new_root / "summary.json")[MODEL]
    new_spec = {**config["model"], "arch": config["training"]["models"][MODEL]["arch"],
                "checkpoint": summary["classifier"]["checkpoint"]}
    specs = {"new": new_spec, "old": load_config(history / "config.yaml")["model"]}
    for weight, spec in specs.items():
        if sha256_file(resolve_path(spec["checkpoint"])) != checked[f"{weight}_checkpoint_sha256"]:
            raise ValueError(f"{weight} checkpoint changed")
    originals = native_images(data["test"], np.arange(len(truth)))
    clean_data = {w: load_arrays(replay / f"{w}_clean.npz") for w in VERSIONS}
    cached, attacked = {}, {}
    cases = list(product(VERSIONS, SHARED_ATTACKS))
    for c, a in cases:
        if c == "old":
            saved, provenance = check_historical_cache(history, a, truth, originals, config["attacks"][a]["epsilon"], 128)
            if provenance != checked["cache"][f"old/{a}"]:
                raise ValueError(f"Changed historical cache: {a}")
            cached[c, a] = saved["adversarial"]
        else:
            cached[c, a], _, _, _ = read_cache(summary["attacks"][a], checked["new_checkpoint_sha256"], manifest, a,
                                                truth, ids, clean_data["new"]["prediction"])
        for w in VERSIONS:
            attacked[w, c, a] = load_arrays(replay / f"{w}_{c}_{a}.npz")
    clean_mask = np.logical_and.reduce([clean_data[w]["prediction"] == truth for w in VERSIONS])
    common = {a: np.flatnonzero(clean_mask & np.logical_and.reduce(
        [attacked[w, c, a]["prediction"] != truth for w, c in product(VERSIONS, repeat=2)])) for a in SHARED_ATTACKS}
    clean_ids = np.flatnonzero(clean_mask)
    device, batch = choose_device(config["device"]), config["evaluation"]["batch_size"]
    all_diagnostics, layer_diagnostics, pixel_diagnostics = [], [], []
    for w, spec in specs.items():
        model, _ = load_classifier({"model": spec}, device)
        view = FeatureView(model, config["features"][MODEL]).eval()
        transforms, detectors = fit_detectors(view, data, config, checked, w, reference, device, batch)
        full_clean_z = projected(view, originals, transforms, device, batch)
        clean_z = {name: feat[clean_ids] for name, feat in full_clean_z.items()}
        del full_clean_z
        clean = scores(detectors, clean_z, truth[clean_ids], batch)
        for method in ("legacy_two", "legacy_three", "automatic_gap_same_refs"):
            same_scores(clean[method], clean_data[w][method][clean_ids])
        if w == "new":
            extra = load_arrays(tap_run / "new_clean.npz")
            for method in ("middle_tap_only", "shallow_tap_only"):
                same_scores(clean[method], extra[method][clean_ids])
        np.savez_compressed(out / f"{w}_clean.npz", ids=clean_ids, **clean)
        for c, a in cases:
            chosen = common[a]
            old_positions = np.searchsorted(clean_ids, chosen)
            clean_subset_z = {name: feat[old_positions] for name, feat in clean_z.items()}
            x = cached[c, a]
            selected = x[chosen] if torch.is_tensor(x) else torch.from_numpy(x[chosen].copy())
            if w == "new":
                delta = (selected - originals[chosen]).flatten(1)
                pixel_diagnostics.append(dict(cache=c, attack=a, samples=len(chosen),
                                              median_linf=median(delta.abs().amax(1).numpy()),
                                              median_rms=median(delta.square().mean(1).sqrt().numpy()),
                                              median_mae=median(delta.abs().mean(1).numpy())))
            # Preserve source evaluation batch composition before choosing the matched rows.
            full = x if torch.is_tensor(x) else torch.from_numpy(x.copy())
            full_adv_z = projected(view, full, transforms, device, batch)
            adv_z = {name: feat[chosen] for name, feat in full_adv_z.items()}
            del full, full_adv_z
            adv_class = attacked[w, c, a]["prediction"][chosen]
            same_wrong = attacked["old", c, a]["prediction"][chosen] == attacked["new", c, a]["prediction"][chosen]
            adv_routed = scores(detectors, adv_z, adv_class, batch)
            adv_true = scores(detectors, adv_z, truth[chosen], batch)
            clean_wrong = scores(detectors, clean_subset_z, adv_class, batch)
            for method in ("legacy_two", "legacy_three", "automatic_gap_same_refs"):
                same_scores(adv_routed[method], attacked[w, c, a][method][chosen])
            if w == c == "new":
                extra = load_arrays(tap_run / f"new_new_{a}.npz")
                for method in ("middle_tap_only", "shallow_tap_only"):
                    same_scores(adv_routed[method], extra[method][chosen])
            arrays = dict(ids=chosen, wrong_class=adv_class, same_wrong=same_wrong)
            for suffix, scores_by_route in (("adv_pred", adv_routed), ("adv_true", adv_true), ("clean_wrong", clean_wrong)):
                arrays.update({f"{key}_{suffix}": value for key, value in scores_by_route.items()})
            for method, normal in clean.items():
                correct, changed, rerouted = adv_true[method], adv_routed[method], clean_wrong[method]
                clean_sample = normal[old_positions]
                shift, route = correct - clean_sample, changed - correct
                np.testing.assert_allclose(shift + route, changed - clean_sample, rtol=0, atol=1e-12)
                auc, tpr = auc_tpr(normal, changed, .05)
                auc_true, _ = auc_tpr(normal, correct, .05)
                same_auc, _ = auc_tpr(normal, changed[same_wrong], .05)
                all_diagnostics.append(dict(weight=w, cache=c, attack=a, metric=method, n_normal=len(normal),
                                            n_positive=len(chosen), n_same_wrong=int(same_wrong.sum()),
                                            normal_median=median(normal), normal_q95=float(np.quantile(normal, .95)),
                                            attack_pred_median=median(changed), attack_true_median=median(correct),
                                            paired_total_mean=float((changed - clean_sample).mean()), total_median=median(changed - clean_sample),
                                            image_mean=float(shift.mean()), image_median=median(shift),
                                            reroute_mean=float(route.mean()), reroute_median=median(route),
                                            shift_at_wrong_mean=float((changed - rerouted).mean()),
                                            route_at_clean_mean=float((rerouted - clean_sample).mean()),
                                            auroc=auc, tpr=tpr, true_class_auroc=auc_true, same_wrong_class_auroc=same_auc))
            for name in transforms:
                change = (adv_z[name] - clean_subset_z[name]).square().mean(1).numpy()
                arrays[f"{name}_displacement"] = change
                layer_diagnostics.append(dict(weight=w, cache=c, attack=a, layer=name,
                                              projected_displacement_median=median(change),
                                              median_norm_clean=median(clean_z[name].square().mean(1).numpy()),
                                              median_norm_adv=median(adv_z[name].square().mean(1).numpy())))
            np.savez_compressed(out / f"{w}_{c}_{a}.npz", **arrays)
            print(f"{w}/{c}/{a}: {len(chosen)} common successes, {same_wrong.sum()} share the wrong class", flush=True)
        write_csv(out / "score_decomposition.csv", all_diagnostics)
        write_csv(out / "layer_displacement.csv", layer_diagnostics)
    write_csv(out / "pixel_displacement.csv", pixel_diagnostics)
    save_json(out / "audit.json", {"replay": str(replay), "tap_run": str(tap_run), "fitted_on": len(reference),
                                  "clean_count": len(clean_ids), "attack_counts": {a: len(i) for a, i in common.items()},
                                  "exact_sum_verified": True, "prior_score_match_verified": True})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/studies/cifar10/csrd_mechanism_replay.yaml")
    config = load_config(p.parse_args().config)
    out = create_run(config, "cifar10-csrd-mechanism-replay")
    print(f"RUN_DIR={out}", flush=True)
    torch.set_num_threads(config["cpu_threads"])
    try:
        with threadpool_limits(limits=config["cpu_threads"]):
            evaluate(config, out)
    except BaseException as error:
        finish_run(out, "failed", error=str(error))
        raise
    finish_run(out, "complete")


if __name__ == "__main__":
    main()
