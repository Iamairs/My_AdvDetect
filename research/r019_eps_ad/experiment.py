"""Fit and evaluate EPS-AD using explicit MSTAR data roles."""
from __future__ import annotations

import csv
import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.nn import functional as F

from advdetect.evaluation import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import save_json, seed_everything, sha256_file
from advdetect.utils.config import resolve_path

from .data import attack_groups, load_classifier, load_split, read_json, scene_holdout, verify_image_disjoint
from .kernel import DeepKernel
from .training import save_checkpoint

KINDS = ("clean", "fgsm_linf", "fgsm_l2")


def _weights(config):
    return {name: resolve_path(path) for name, path in config["checkpoints"].items()}


def fit_perturbations(model, images, labels, epsilon):
    """Generate the two upstream training inputs from one classifier gradient."""
    if not 0 < epsilon <= 1:
        raise ValueError("Training epsilon must use the [0, 1] image scale")
    with torch.enable_grad():
        inputs = images.detach().requires_grad_(True)
        logits = model(inputs)
        grad, = torch.autograd.grad(F.cross_entropy(logits, labels), inputs)
    if not grad.isfinite().all():
        raise FloatingPointError("Nonfinite classifier input gradient")
    flat = grad.flatten(1)
    radius = epsilon * math.sqrt(flat.shape[1])
    unit = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    linf = (images + epsilon * grad.sign()).clamp(0, 1)
    l2 = (images + radius * unit.reshape_as(images)).clamp(0, 1)
    if ((linf - images).abs().max() > epsilon + 1e-6
            or (l2 - images).flatten(1).norm(dim=1).max() > radius + 1e-6):
        raise ValueError("Training perturbation exceeds its configured norm budget")
    return linf, l2


def _eps_prefixes(model, images, candidates, device, seed):
    with torch.no_grad():
        batch = images.to(device)
        generator = torch.Generator(device=device).manual_seed(seed)
        results = {step: value.cpu() for step, value in model.eps_prefixes(batch, candidates, generator)}
        if any(not values.isfinite().all() for values in results.values()):
            raise FloatingPointError("Nonfinite EPS values")
        return results


def _eps_binding(config, root, checkpoint, device):
    return {
        "format": "eps_ad_mstar_train_v1",
        "conversion_sha256": sha256_file(root / "conversion_manifest.json"),
        "score_sha256": sha256_file(checkpoint),
        "classifier_sha256": {name: sha256_file(path) for name, path in _weights(config).items()},
        "probe_candidates": config["probe_candidates"], "batch_size": config["batch_size"],
        "epsilon": config["kernel_training"]["attack_epsilon"], "l2_rule": "epsilon * sqrt(pixel_count)",
        "seed": config["seed"], "device": str(device), "torch": str(torch.__version__),
    }


def _read_eps_cache(directory, binding):
    manifest = read_json(directory / "manifest.json")
    if manifest["binding"] != binding:
        raise ValueError("Training EPS cache settings or resource hashes differ")
    expected = {(group, kind, step) for group, kinds in _cache_groups(binding).items()
                for kind in kinds for step in binding["probe_candidates"]}
    actual = {(row["group"], row["kind"], row["step"]) for row in manifest["arrays"]}
    if actual != expected or len(manifest["arrays"]) != len(expected):
        raise ValueError("Training EPS cache arrays are missing or duplicated")
    values = {}
    for row in manifest["arrays"]:
        key = (row["group"], row["kind"], row["step"])
        path = directory / _array_name(*key)
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Training EPS cache checksum differs: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (len(manifest["entries"]), 1, 128, 128):
            raise ValueError(f"Training EPS cache dimensions differ: {path}")
        values[key] = array
    return manifest, values


def _cache_groups(binding):
    return {"shared": KINDS[:1], **{name: KINDS[1:] for name in binding["classifier_sha256"]}}


def _array_name(group, kind, step):
    return f"{group}_{kind}_{step}.npy"


def cache_train_eps(config, score, score_checkpoint, work_dir, device):
    root = resolve_path(config["dataset_root"])
    directory = work_dir / "train_eps"
    binding = _eps_binding(config, root, score_checkpoint, device)
    if (directory / "manifest.json").is_file():
        _read_eps_cache(directory, binding)
        return
    train = load_split(root, "train")
    directory.mkdir(exist_ok=True)
    candidates = binding["probe_candidates"]
    batch_size = binding["batch_size"]
    records = []
    for group, kinds in _cache_groups(binding).items():
        classifier = None if group == "shared" else load_classifier(
            _weights(config)[group], root, train.classes, device
        )
        arrays = {}
        for kind in kinds:
            for step in candidates:
                path = directory / _array_name(group, kind, step)
                arrays[kind, step] = np.lib.format.open_memmap(
                    path, mode="w+", dtype=np.float32, shape=tuple(train.images.shape)
                )
        for start in range(0, len(train.images), batch_size):
            stop = min(start + batch_size, len(train.images))
            images = train.images[start:stop]
            batches = (images,) if classifier is None else fit_perturbations(
                classifier, images.to(device), train.labels[start:stop].to(device), binding["epsilon"]
            )
            for kind, batch in zip(kinds, batches, strict=True):
                for step, eps in _eps_prefixes(score, batch, candidates, device, binding["seed"] + 1000 + start).items():
                    arrays[kind, step][start:stop] = eps.numpy()
        for (kind, step), array in arrays.items():
            array.flush()
            path = directory / _array_name(group, kind, step)
            records.append({"group": group, "kind": kind, "step": step, "sha256": sha256_file(path)})
        del arrays, array, classifier
        print(f"EPS cache {group}: {len(train.images)} samples", flush=True)
    temporary = directory / "manifest.tmp"
    save_json(temporary, {"binding": binding, "entries": train.entries, "scenes": train.scenes, "arrays": records})
    temporary.replace(directory / "manifest.json")


def _balanced_reference(labels, pool, count, seed):
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    if not len(classes) <= count <= len(pool):
        raise ValueError("Reference pool must accommodate the configured reference count")
    buckets = [rng.permutation(pool[labels[pool] == label]).tolist() for label in classes]
    if not all(buckets):
        raise ValueError("Every class must have at least one reference image")
    selected = []
    while len(selected) < count:
        for bucket in buckets:
            if bucket and len(selected) < count:
                selected.append(bucket.pop())
    return np.asarray(sorted(selected))


def _kernel_roles(manifest, config):
    settings = config["kernel_training"]
    scenes = np.asarray(manifest["scenes"])
    labels = np.asarray([row["label"] for row in manifest["entries"]])
    seed = config["seed"]
    remaining, selection = scene_holdout(scenes, settings["selection_scene_fraction"], seed + 2000)
    fit_local, bank_local = scene_holdout(scenes[remaining], settings["reference_scene_fraction"], seed + 2001)
    fit = remaining[fit_local]
    bank = _balanced_reference(labels, remaining[bank_local], settings["reference_count"], seed + 2002)
    for ids in (fit, selection, bank):
        if set(labels[ids]) != set(labels):
            raise ValueError("A deep-kernel data role has missing classes")
    for a, b in ((fit, bank), (fit, selection), (bank, selection)):
        if set(scenes[a]) & set(scenes[b]):
            raise ValueError("Kernel fit, development and reference scenes must be disjoint")
        verify_image_disjoint([manifest["entries"][i] for i in a], [manifest["entries"][i] for i in b])
    return fit, selection, bank


def _take(values, indices, device):
    return torch.from_numpy(np.array(values[indices], copy=True)).to(device)


@torch.no_grad()
def _rank_kernel(model, arrays, ids, reference, device, batch_size):
    model.eval()
    scores = []
    for values in arrays:
        scores.append(torch.cat([
            model.score(_take(values, ids[start:start + batch_size], device), reference).cpu()
            for start in range(0, len(ids), batch_size)
        ]).numpy())
    truth = np.repeat([0, 1], len(ids))
    aucs = [float(roc_auc_score(truth, np.r_[scores[0], adversarial])) for adversarial in scores[1:]]
    return float(np.mean(aucs)), aucs


def fit_kernels(config, score_checkpoint, work_dir, device):
    root = resolve_path(config["dataset_root"])
    cache = work_dir / "train_eps"
    binding = _eps_binding(config, root, score_checkpoint, device)
    manifest, store = _read_eps_cache(cache, binding)
    fit, selection, bank = _kernel_roles(manifest, config)
    settings = config["kernel_training"]
    batch_size, epochs = settings["batch_size"], settings["epochs"]
    if batch_size < 4 or batch_size % 2 or len(fit) < batch_size or min(epochs, settings["selection_every"]) < 1:
        raise ValueError("Deep kernel requires positive epochs and sufficient samples for an even batch")
    output = work_dir / "detectors"
    output.mkdir(exist_ok=True)
    roles = {"fit": fit.tolist(), "selection": selection.tolist(), "reference": bank.tolist()}
    save_json(output / "data_roles.json", roles)
    for name in config["checkpoints"]:
        best = None
        history = []
        for probe in binding["probe_candidates"]:
            seed_everything(config["seed"])
            rng = np.random.default_rng(config["seed"] + 3000)
            clean = store["shared", "clean", probe]
            linf = store[name, "fgsm_linf", probe]
            l2 = store[name, "fgsm_l2", probe]
            detector = DeepKernel(128, settings["feature_dim"], settings["mixture"]).to(device)
            sample = rng.choice(fit, size=min(128, len(fit)), replace=False)
            detector.eval()
            detector.initialize_widths(_take(clean, sample, device))
            optimizer = torch.optim.Adam(detector.parameters(), lr=settings["learning_rate"])
            reference_eps = _take(clean, bank, device)
            for epoch in range(1, epochs + 1):
                clean_order, linf_order, l2_order = (rng.permutation(fit) for _ in range(3))
                detector.train()
                half = batch_size // 2
                losses = []
                for start in range(0, len(fit) - batch_size + 1, batch_size):
                    negative = _take(clean, clean_order[start:start + batch_size], device)
                    positive = torch.cat((_take(linf, linf_order[start:start + half], device),
                                          _take(l2, l2_order[start:start + half], device)))
                    optimizer.zero_grad(set_to_none=True)
                    loss = detector.loss(negative, positive, settings["variance_floor"])
                    if not loss.isfinite():
                        raise FloatingPointError(f"Nonfinite MMD objective for {name} at epoch {epoch}")
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                if epoch % settings["selection_every"] and epoch != epochs:
                    continue
                detector.eval()
                with torch.no_grad():
                    reference = detector.reference(reference_eps)
                mean_auc, aucs = _rank_kernel(detector, (clean, linf, l2), selection, reference, device, batch_size)
                row = {"probe": probe, "epoch": epoch, "loss": float(np.mean(losses)),
                       "selection_auroc": mean_auc, "fgsm_auroc": aucs[0], "fgsm_l2_auroc": aucs[1]}
                history.append(row)
                rank = (mean_auc, -probe, -epoch)
                if best is None or rank > best[0]:
                    best = (rank, row, {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()},
                            tuple(value.cpu() for value in reference))
            print(f"{name}: deep kernel probe {probe} complete", flush=True)
        _, chosen, state, reference = best
        save_checkpoint(output / f"{name}.pt", {
            "format": "eps_ad_mstar_kernel_v1", "binding": binding, "model": name,
            "settings": settings, "chosen": chosen, "roles": roles, "reference": reference,
            "state": state, "train_eps_manifest_sha256": sha256_file(cache / "manifest.json"),
        })
        save_json(output / f"{name}_history.json", {"selected": chosen, "history": history})


def _evaluation_scores(config, score, images, device, cutoffs, seed):
    batch_size = config["batch_size"]
    result = {k: [] for k in cutoffs}
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        if isinstance(batch, np.ndarray):
            batch = torch.from_numpy(np.array(batch, copy=True))
        if not batch.isfinite().all() or batch.min() < 0 or batch.max() > 1:
            raise ValueError("Evaluation pixels must be finite and in [0, 1]")
        for step, eps in _eps_prefixes(score, batch, cutoffs, device, seed + start).items():
            result[step].append(eps)
    return {step: torch.cat(batches) for step, batches in result.items()}


@torch.no_grad()
def _detector_scores(detector, reference, values, device, size):
    return torch.cat([detector.score(batch.to(device), reference).cpu()
                      for batch in values.split(size)]).numpy()


def evaluate(config, score, score_checkpoint, work_dir, result_dir, device):
    root = resolve_path(config["dataset_root"])
    test = load_split(root, "test")
    binding = _eps_binding(config, root, score_checkpoint, device)
    groups = attack_groups(config, root, test, binding["classifier_sha256"])
    protocol = config["calibration"]["protocol"]
    if protocol == "source_val":
        calibration = load_split(root, "val")
        eval_ids = np.arange(len(test.images))
        cal_ids = np.arange(len(calibration.images))
    elif protocol == "target_scene_holdout":
        calibration = test
        eval_ids, cal_ids = scene_holdout(test.scenes, config["calibration"]["target_scene_fraction"],
                                          config["seed"] + 4000)
    else:
        raise ValueError("Choose calibration.protocol=source_val or target_scene_holdout before evaluation")
    cal_entries = [calibration.entries[i] for i in cal_ids]
    eval_entries = [test.entries[i] for i in eval_ids]
    verify_image_disjoint(cal_entries, eval_entries)
    train_eps = work_dir / "train_eps" / "manifest.json"
    training_manifest = read_json(train_eps)
    verify_image_disjoint(training_manifest["entries"], cal_entries)
    verify_image_disjoint(training_manifest["entries"], eval_entries)
    save_json(result_dir / "data_roles.json", {
        "protocol": protocol, "calibration": cal_entries, "test": eval_entries,
        "calibration_train_shared_parent_scenes": len(
            {calibration.scenes[i] for i in cal_ids} & set(training_manifest["scenes"])
        ),
    })
    states = {name: torch.load(work_dir / "detectors" / f"{name}.pt", map_location="cpu", weights_only=True)
              for name in groups}
    for name, state in states.items():
        if (state.get("format") != "eps_ad_mstar_kernel_v1" or state["model"] != name
                or state["settings"] != config["kernel_training"]
                or state["train_eps_manifest_sha256"] != sha256_file(train_eps)
                or state["binding"] != training_manifest["binding"]):
            raise ValueError(f"Detector binding differs for {name}")
        # Training EPS may be produced on a different device from final scoring.
        if any(value != state["binding"][key] for key, value in binding.items() if key not in {"device", "torch"}):
            raise ValueError(f"Detector uses incompatible score or data settings: {name}")
    cutoffs = sorted({state["chosen"]["probe"] for state in states.values()})
    seed, batch_size = config["seed"], config["batch_size"]
    clean = _evaluation_scores(config, score, test.images[eval_ids], device, cutoffs, seed + 5000)
    cal = _evaluation_scores(config, score, calibration.images[cal_ids], device, cutoffs, seed + 6000)
    labels = test.labels[eval_ids].numpy()
    results = []
    for name, state in states.items():
        probe = state["chosen"]["probe"]
        settings = state["settings"]
        detector = DeepKernel(128, settings["feature_dim"], settings["mixture"]).to(device)
        detector.load_state_dict(state["state"], strict=True)
        detector.eval().requires_grad_(False)
        reference = tuple(value.to(device) for value in state["reference"])
        clean_scores = _detector_scores(detector, reference, clean[probe], device, batch_size)
        cal_scores = _detector_scores(detector, reference, cal[probe], device, batch_size)
        threshold = calibrate_threshold(cal_scores, config["target_fpr"])
        model_dir = result_dir / name
        model_dir.mkdir()
        save_json(model_dir / "calibration.json", {**threshold, "protocol": protocol, "probe_steps": probe})
        np.savez_compressed(model_dir / "clean_scores.npz", ids=eval_ids, labels=labels, scores=clean_scores,
                            calibration_ids=cal_ids, calibration_scores=cal_scores)
        for token, adv, cp, ap in groups[name]:
            adv_eps = _evaluation_scores(config, score, adv if len(eval_ids) == len(adv) else adv[eval_ids],
                                         device, (probe,), seed + 5000)[probe]
            adv_scores = _detector_scores(detector, reference, adv_eps, device, batch_size)
            cp, ap = cp[eval_ids], ap[eval_ids]
            metrics = detection_metrics(clean_scores, adv_scores, cp, ap, labels, threshold)
            correct, success = cp == labels, (cp == labels) & (ap != labels)
            tau = float("inf") if threshold["threshold"] is None else threshold["threshold"]
            roc_tpr = None
            if correct.any() and success.any():
                fpr, tpr, _ = roc_curve(np.r_[np.zeros(correct.sum()), np.ones(success.sum())],
                                        np.r_[clean_scores[correct], adv_scores[success]], drop_intermediate=False)
                roc_tpr = float(tpr[fpr <= config["target_fpr"]].max())
            results.append({"model": name, "attack": token, "probe_steps": probe,
                            "calibration_protocol": protocol, **metrics,
                            "calibration_fpr": threshold["empirical_calibration_fpr"],
                            "clean_fpr_correct": float((clean_scores[correct] > tau).mean()) if correct.any() else None,
                            "tpr_at_test_roc_fpr": roc_tpr})
            np.savez_compressed(model_dir / f"{token}_scores.npz", ids=eval_ids, labels=labels,
                                clean_predictions=cp, adv_predictions=ap, scores=adv_scores, attack_success=success)
            print(f"{name}/{token}: {int(success.sum())} successful perturbations", flush=True)
    save_json(result_dir / "metrics.json", results)
    with (result_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
