"""Fit only frozen training references and verify the differentiable scorer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import sha256_file
from advdetect.utils.config import resolve_path
from research.r037_aspect_adaptive.core import AspectDetector, Encoder, evaluate
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@torch.no_grad()
def collect(encoder, images, batch_size, device):
    logits, features = [], []
    for part in images.split(batch_size):
        score, layers = encoder(part.to(device))
        logits.append(score.cpu().numpy())
        features.append([layer.cpu().numpy() for layer in layers])
    return np.concatenate(logits), [np.concatenate(group) for group in zip(*features)]


def fit_state(features, labels, angles, reference_config):
    from research.r036_mstar_aspect_subspace import evaluate_aspect as source

    source.CFG.update(reference_config)
    encoded, pca = [], []
    for values in features:
        values = values.astype(np.float64)
        mean = values.mean(0)
        _, _, vh = np.linalg.svd(values - mean, full_matrices=False)
        basis = vh[:32].T
        coordinates = (values - mean) @ basis
        std = np.maximum(coordinates.std(0), 1e-5)
        encoded.append(coordinates / std)
        pca.append({key: torch.from_numpy(item.copy())
                    for key, item in (("mean", mean), ("basis", basis), ("std", std))})
    ref = source.Reference(np.concatenate(encoded, 1), labels, angles)
    bins = 360 // reference_config["angle_grid"]
    means, bases, sigmas = [], [], []
    for cls in range(len(source.CLASSES)):
        blocks = [ref.neighborhood(cls, index, "angle") for index in range(bins)]
        means.append(np.stack([block[0] for block in blocks]))
        bases.append(np.stack([block[1] for block in blocks]))
        sigmas.append(np.stack([block[2] for block in blocks]))
    ref.neighborhood.cache_clear()
    return {"pca": pca, "parallel_sigma": reference_config["parallel_sigma"],
            "means": torch.from_numpy(np.stack(means)),
            "bases": torch.from_numpy(np.stack(bases)),
            "sigmas": torch.from_numpy(np.stack(sigmas))}


def pixel_gradient_check(detector, images, bins, labels):
    device = detector.means.device
    x = images[:1].to(device).clone().requires_grad_(True)
    angle = bins[:1].to(device)
    logits, values = detector.encode(x)
    target = logits.detach().clone()
    target[:, labels[0]] = -torch.inf
    target = target.argmax(1)
    score = detector.score_coordinates(values, target, angle)
    gradient = torch.autograd.grad(score.sum(), x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    interior = ((x.detach() > .02) & (x.detach() < .98)).flatten()
    masked = gradient.abs().flatten().masked_fill(~interior, -torch.inf)
    if not torch.isfinite(masked.max()):
        raise ValueError("No interior pixel for an input-gradient check")
    index = int(masked.argmax())
    analytical = float(gradient.flatten()[index])
    trials = []
    for h in (1e-3, 3e-4, 1e-4):
        plus, minus = x.detach().clone(), x.detach().clone()
        plus.flatten()[index] += h
        minus.flatten()[index] -= h
        with torch.no_grad():
            fp = detector(plus, angle, target)[1]
            fm = detector(minus, angle, target)[1]
        finite = float((fp - fm) / (2 * h))
        relative = abs(finite - analytical) / max(abs(finite), abs(analytical), 1e-8)
        trials.append({"h": h, "finite": finite, "analytical": analytical, "relative_error": relative})
    if min(row["relative_error"] for row in trials) > .2:
        raise AssertionError(f"Input gradient does not match finite differences: {trials}")
    return trials


def prepare(config, name, folder):
    model_info = config["models"][name]
    reference_binding = read(resolve_path(model_info["binding"]))
    stage = resolve_path(model_info["benchmark"]) / reference_binding["stage"]
    evaluation_config = read(stage / "evaluation_config.json")
    checkpoint = resolve_path(evaluation_config["checkpoint"])
    assert sha256_file(checkpoint) == reference_binding["checkpoint_sha256"]
    device = torch.device(config["device"])
    root, classes, test, labels, test_rows = read_data({**evaluation_config, "split": "test"})
    _, train_classes, train, train_labels, train_rows = read_data({**evaluation_config, "split": "train"})
    _, val_classes, val, val_labels, val_rows = read_data({**evaluation_config, "split": "val"})
    assert classes == train_classes == val_classes
    assert sha256_file(root / "conversion_manifest.json") == reference_binding["dataset_sha256"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_classifier_dataset(payload, root)
    encoder = Encoder(MstarClassifier(payload).eval().requires_grad_(False), reference_binding["taps"]).to(device)
    head = folder / "head.pt"
    history = folder / "normal_state.npz"
    marker = folder / "prepared.json"
    if marker.is_file():
        archived = read(marker)
        assert sha256_file(head) == archived["head_sha256"]
        assert sha256_file(history) == archived["normal_sha256"]
        state = torch.load(head, map_location="cpu", weights_only=True)
        detector = AspectDetector(encoder, state).to(device).eval()
        with np.load(history) as saved:
            normal = {key: saved[key].copy() for key in saved.files}
    else:
        from research.r036_mstar_aspect_subspace.replay_linear import metadata

        angles = metadata(root, {"train": train_rows, "cal": val_rows, "normal": test_rows})
        _, features = collect(encoder, train, config["capture_batch_size"], device)
        with threadpool_limits(limits=2):
            state = fit_state(features, train_labels.numpy(), angles["train"], config["reference"])
        temporary = head.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(head)
        detector = AspectDetector(encoder, state).to(device).eval()
        bin_size = config["reference"]["angle_grid"]
        bins = torch.from_numpy(np.rint(angles["normal"] / bin_size).astype(np.int64) % (360 // bin_size))
        val_bins = torch.from_numpy(np.rint(angles["cal"] / bin_size).astype(np.int64) % (360 // bin_size))
        pred, scores = evaluate(detector, test, bins, config["capture_batch_size"])
        val_pred, val_scores = evaluate(detector, val, val_bins, config["capture_batch_size"])
        with np.load(resolve_path(model_info["scores"])) as frozen:
            archived = frozen["normal_Aspect-Subspace"]
            np.testing.assert_allclose(scores, archived, rtol=2e-5, atol=2e-6)
            max_error = float(np.abs(scores - archived).max())
        with np.load(stage / "clean_scores.npz") as frozen:
            np.testing.assert_array_equal(pred, frozen["predictions"])
        normal = {"predictions": pred, "scores": scores, "bins": bins.numpy(),
                  "val_predictions": val_pred, "val_scores": val_scores, "val_bins": val_bins.numpy(),
                  "max_archival_score_error": np.array(max_error)}
        temporary = history.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **normal)
        temporary.replace(history)
        marker.write_text(json.dumps({"head_sha256": sha256_file(head),
                                      "normal_sha256": sha256_file(history)}, indent=2), encoding="utf-8")
    calibration17 = np.array([row["id"] for row in reference_binding["cal"]], dtype=np.int64)
    assert [val_rows[i] for i in calibration17] == reference_binding["cal"]
    selection = np.setdiff1d(np.arange(len(val)), calibration17)
    gradient_check = pixel_gradient_check(
        detector, val[selection], torch.from_numpy(normal["val_bins"][selection]), val_labels[selection]
    )
    (folder / "gradient_check.json").write_text(json.dumps(gradient_check, indent=2), encoding="utf-8")
    print(f"{name}: cached-score agreement and complete input-gradient checks passed", flush=True)
    return detector, test, labels.numpy(), normal, evaluation_config, calibration17, (val, val_labels, selection)
