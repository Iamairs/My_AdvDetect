"""Verified MSTAR splits and read-only standard-attack cache bindings."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset, validate_mstar_dataset
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import sha256_file
from advdetect.utils.config import resolve_path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Split:
    images: torch.Tensor
    labels: torch.Tensor
    entries: list[dict]
    scenes: list[str]
    classes: list[str]


def load_split(root, name):
    manifest = validate_mstar_dataset(root)
    dataset = MstarImages(root / name)
    records = {row["output"]: row for row in manifest["records"] if row["model_split"] == name}
    if dataset.classes != manifest["class_names"] or len(dataset) != len(records):
        raise ValueError(f"MSTAR {name} class order or sample count differs from the conversion manifest")
    images, labels, entries, scenes = [], [], [], []
    for index, (filename, expected_label) in enumerate(dataset.dataset.samples):
        path = Path(filename)
        relative = path.relative_to(root).as_posix()
        record = records[relative]
        digest = sha256_file(path)
        if digest != record["png_sha256"]:
            raise ValueError(f"MSTAR image differs from conversion manifest: {relative}")
        image, label, sample_id = dataset[index]
        if sample_id != index or label != expected_label or tuple(image.shape) != (1, 128, 128):
            raise ValueError(f"Unexpected MSTAR sample: {relative}")
        images.append(image)
        labels.append(label)
        scenes.append(record["parent_scene"])
        entries.append({"id": index, "label": label, "path": relative, "png_sha256": digest})
    return Split(torch.stack(images), torch.tensor(labels), entries, scenes, dataset.classes)


def scene_holdout(scenes, fraction, seed):
    """Choose complete scenes, returning split-local sample IDs."""
    groups = sorted(set(scenes))
    if not 0 < fraction < 1 or len(groups) < 2 or not all(groups):
        raise ValueError("Scene holdout requires valid scene IDs and two nonempty partitions")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    heldout = set(groups[:count])
    mask = np.isin(scenes, list(heldout))
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def verify_image_disjoint(left, right):
    if {row["png_sha256"] for row in left} & {row["png_sha256"] for row in right}:
        raise ValueError("Image hashes overlap between data roles")


def load_classifier(checkpoint, root, classes, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_classifier_dataset(payload, root)
    if payload["class_names"] != classes or payload["image_size"] != 128:
        raise ValueError(f"MSTAR checkpoint class order or image size differs: {checkpoint}")
    return MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)


def attack_groups(config, root, split, weight_hashes):
    cache = resolve_path(config["evaluation_cache"])
    metadata = read_json(cache / "metadata.json")
    inputs = read_json(cache / "inputs.json")
    if metadata["status"] != "complete":
        raise ValueError("The standard-attack cache is incomplete")
    if (inputs["split"] != "test" or inputs["class_names"] != split.classes
            or inputs["samples"] != split.entries
            or inputs["conversion_manifest_sha256"] != sha256_file(root / "conversion_manifest.json")):
        raise ValueError("The standard-attack cache belongs to another MSTAR test split")
    rows = read_json(cache / "summary.json")
    model_keys = config["checkpoints"].keys()
    expected = {(model, attack, budget) for model in model_keys
                for attack in ("pgd", "autoattack") for budget in (4, 8)}
    available = [row for row in rows if row["model"] in model_keys]
    actual = {(row["model"], row["attack"]["name"], row["epsilon_pixels"]) for row in available}
    if actual != expected or len(available) != len(expected):
        raise ValueError("Standard-attack cache does not cover the configured models, attacks, and budgets")
    groups = {name: [] for name in model_keys}
    for row in available:
        name, budget = row["model"], row["epsilon_pixels"]
        token = f'{row["attack"]["name"]}_{budget}_255'
        folder = cache / name / token
        if (read_json(folder / "manifest.json") != row
                or inputs["checkpoint_sha256"][name] != weight_hashes[name]
                or row["checkpoint_sha256"] != weight_hashes[name]
                or row["attack"]["norm"] != "Linf"
                or not np.isclose(row["attack"]["epsilon"], budget / 255, rtol=0, atol=1e-12)):
            raise ValueError(f"Attack manifest or bound checkpoint differs: {folder}")
        image_path, scores_path = folder / "adv_images.npy", folder / "scores.npz"
        if sha256_file(image_path) != row["adv_sha256"] or sha256_file(scores_path) != row["scores_sha256"]:
            raise ValueError(f"Attack cache checksum differs: {folder}")
        images = np.load(image_path, mmap_mode="r", allow_pickle=False)
        if images.shape != tuple(split.images.shape) or images.dtype != np.float32:
            raise ValueError(f"Attack cache dimensions differ: {folder}")
        with np.load(scores_path, allow_pickle=False) as scores:
            np.testing.assert_array_equal(scores["labels"], split.labels.numpy())
            np.testing.assert_array_equal(scores["sample_ids"], np.arange(len(split.labels)))
            clean, adversarial = scores["clean_predictions"], scores["adv_predictions"]
            labels = scores["labels"]
            if clean.shape != labels.shape or adversarial.shape != labels.shape:
                raise ValueError(f"Attack cache prediction dimensions differ: {folder}")
            success = (clean == labels) & (adversarial != labels)
            np.testing.assert_array_equal(scores["attack_success"], success)
            if int(success.sum()) != row["successful_attacks"]:
                raise ValueError(f"Attack cache success count differs: {folder}")
            groups[name].append((token, images, clean, adversarial))
    return groups
