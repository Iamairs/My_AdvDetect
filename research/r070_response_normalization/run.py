"""Compare JPEG response scores with a threshold fixed on 17 degree images."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch
import yaml

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.detectors.proposed.jad import JADDetector, jpeg_batch
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import sha256_file
from research.r026_paper_detectors.mstar_paper_detectors import load_benchmark, summarize
from scripts.studies.mstar_render_comparison.evaluate import find_archived_group
from scripts.studies.mstar_render_comparison.run import read_json, write_csv
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data

METHODS = ("shallow", "deep", "jad", "relative_deep", "relative_jad")


@torch.inference_mode()
def measure(detector, images, batch_size):
    parts = []
    for start in range(0, len(images), batch_size):
        x = torch.from_numpy(np.array(images[start:start + batch_size], copy=True))
        shallow, deep = detector._features(x.to(detector.device, memory_format=torch.channels_last))
        jpeg_shallow, jpeg_deep = detector._features(jpeg_batch(x, detector.quality).to(detector.device))
        ds = (shallow - jpeg_shallow).norm(dim=1)
        dd = (deep - jpeg_deep).norm(dim=1)
        relative_shallow = ds / shallow.norm(dim=1).clamp_min(detector.eps)
        relative_deep = dd / deep.norm(dim=1).clamp_min(detector.eps)
        parts.append(torch.stack((ds, dd, dd / ds.clamp_min(detector.eps), relative_deep,
                                  relative_deep / relative_shallow.clamp_min(detector.eps)), dim=1).cpu().numpy())
    return np.concatenate(parts)


def linear_inputs(stage, binding, dataset, device):
    config = read_json(stage / "evaluation_config.json")
    config["dataset_root"] = str(dataset)
    weight = Path(config["checkpoint"])
    weight = stage.parent / weight.parent.name / weight.name
    weight_hash = sha256_file(weight)
    data_hash = sha256_file(dataset / "conversion_manifest.json")
    if (weight_hash, data_hash) != (binding["checkpoint_sha256"], binding["dataset_sha256"]):
        raise ValueError("Linear model or dataset differs from the archived run")
    payload = torch.load(weight, weights_only=True, map_location="cpu")
    validate_classifier_dataset(payload, dataset)
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval()
    _, _, val, _, val_rows = read_data({**config, "split": "val"})
    _, classes, test, labels, entries = read_data({**config, "split": "test"})
    ids = [row["id"] for row in binding["cal"]]
    if read_json(stage / "split.json")["calibration"] != [val_rows[i] for i in ids]:
        raise ValueError("Linear validation split differs from the archived run")

    def groups():
        for condition in config["conditions"]:
            pair, reason = find_archived_group(config, condition, data_hash, weight_hash, classes, entries)
            if pair is None:
                raise ValueError(f"{condition}: {reason}")
            path, score_path = pair
            if sha256_file(path) != binding["cache_sha256"][condition]:
                raise ValueError(f"Linear attack archive differs for {condition}")
            with np.load(score_path, allow_pickle=False) as scores:
                np.testing.assert_array_equal(scores["sample_ids"], np.arange(len(labels)))
                np.testing.assert_array_equal(scores["labels"], labels.numpy())
                yield condition, path, scores["clean_predictions"], scores["adv_predictions"]

    return model, val[ids], test, labels.numpy(), groups()


def evaluate(variant, inputs, detector_config, archived, config, device, output):
    model, val, test, labels, groups = inputs
    detector = JADDetector(model, detector_config, device)
    batch = config["batch_size"]
    source = measure(detector, val.numpy(), batch)
    target = measure(detector, test.numpy(), batch)
    thresholds = [calibrate_threshold(scores, config["target_fpr"]) for scores in source.T]
    arrays = {"calibration": source, "clean": target, "labels": labels, "methods": np.array(METHODS)}
    rows = []
    if archived is not None:
        for key, values in (("calibration", source), ("clean", target)):
            np.testing.assert_allclose(values[:, 2], archived[key], rtol=1e-4, atol=2e-6)
    for condition, path, cp, ap in groups:
        adv = measure(detector, np.load(path, mmap_mode="r", allow_pickle=False), batch)
        if archived is not None:
            np.testing.assert_allclose(adv[:, 2], archived[condition], rtol=1e-4, atol=2e-6)
        arrays[condition] = adv
        arrays[f"{condition}_clean_predictions"] = cp
        arrays[f"{condition}_adv_predictions"] = ap
        for j, name in enumerate(METHODS):
            values = summarize("resnet18", name, condition, target[:, j], adv[:, j], cp, ap, labels, thresholds[j])
            rows.append(dict(variant=variant, **values, source_p95=np.quantile(source[:, j], 0.95),
                             target_p95=np.quantile(target[:, j], 0.95)))
        print(f"{variant} {condition}", flush=True)
    np.savez_compressed(output / f"{variant}_scores.npz", **arrays)
    return rows


def main():
    config = yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text(encoding="utf-8"))
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_num_threads(config["cpu_threads"])
    sqrt = ROOT / config["sqrt_archive"]
    source_cfg = yaml.safe_load((sqrt / "config.yaml").read_text(encoding="utf-8"))
    saved = read_json(sqrt / "resnet18_configuration.json")
    previous, _, manifest, weight, model, val, test, labels, groups = load_benchmark(source_cfg, "resnet18", device)
    ids = [row["id"] for row in manifest["calibration"]]
    if (sha256_file(weight), sha256_file(previous / "split_manifest.json"), ids) != (
            saved["checkpoint_sha256"], saved["split_sha256"], saved["calibration_ids"]):
        raise ValueError("Sqrt inputs differ from the archived JAD run")
    with np.load(sqrt / "resnet18_scores.npz", allow_pickle=False) as archived:
        rows = evaluate("sqrt", (model, val[ids], test, labels, groups), saved["detector"],
                        archived, config, device, output)

    inputs = linear_inputs(ROOT / config["linear_stage"], read_json(ROOT / config["linear_binding"]),
                           ROOT / config["linear_dataset"], device)
    rows.extend(evaluate("linear", inputs, saved["detector"], None, config, device, output))
    write_csv(output / "metrics.csv", rows)
    print(f"Complete {output}", flush=True)


if __name__ == "__main__":
    main()
