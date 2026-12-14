import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "src"),
    str(ROOT / "research/r028_layer_information"),
]
from advdetect.datasets.phoenix import read_header
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import sha256_file
from evaluate_six_attacks import read_cache
from research.r024_csrd_model_discovery.discover import Point, capture

CFG = yaml.safe_load((STUDY / "config.yaml").read_text(encoding="utf-8"))
OUT = ROOT / CFG["output_dir"]
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / CFG["feature_run"]
SPEC = json.loads((ROOT / CFG["frozen_score_manifest"]).read_text(encoding="utf-8"))
ROLES = ["normal", *CFG["standard_conditions"], *CFG["extended_conditions"]]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def metadata():
    saved = OUT / "角度元数据.json"
    if saved.is_file():
        return read(saved)
    root = ROOT / CFG["dataset_root"]
    conv = root / "conversion_manifest.json"
    assert sha256_file(conv) == SPEC["dataset_manifest_sha256"]
    data = read(conv)
    paths = {r["output"]: r for r in data["records"]}
    seed_config = yaml.safe_load((SOURCE / "config.yaml").read_text(encoding="utf-8"))
    original = ROOT / seed_config["baseline_runs"]["resnet18"] / "split_manifest.json"
    split = read(original)
    result = {}
    for name in ("train", "test"):
        storage = []
        for row in split[name]:
            rec = paths[row["path"]]
            assert rec["png_sha256"] == row["png_sha256"]
            raw = Path(CFG["raw_root"]) / rec["source"]
            if not raw.is_file():
                raise FileNotFoundError(raw)
            assert sha256_file(raw) == rec["source_sha256"]
            h, *_ = read_header(raw)
            assert h["ParentScene"] == rec["parent_scene"]
            angle = float(h["TargetAz"]) % 360
            storage.append(
                dict(
                    **row,
                    angle=angle,
                    scene=rec["parent_scene"],
                    serial=rec["target_serial"],
                    depression=rec["depression_degrees"],
                    raw_sha256=rec["source_sha256"],
                )
            )
        result[name] = storage
        print(name, len(storage), "angles", flush=True)
    for k in ("raw_sha256", "png_sha256", "scene"):
        assert not {x[k] for x in result["train"]} & {x[k] for x in result["test"]}
    save(saved, result)
    return result


def prepare(model, caption, records):
    scoreinfo = SPEC["models"][caption]
    path = ROOT / scoreinfo["file"]
    assert sha256_file(path) == scoreinfo["file_sha256"]
    audit = read(ROOT / scoreinfo["audit"])
    layers = audit["layers"]
    origin = read(SOURCE / f"{model}_inputs.json")
    assert origin["checkpoint_sha256"] == scoreinfo["checkpoint_sha256"]
    assert origin["dataset_sha256"] == SPEC["dataset_manifest_sha256"]
    with (
        np.load(SOURCE / f"{model}_features.npz", allow_pickle=False) as data,
        np.load(path, allow_pickle=False) as held,
    ):
        np.testing.assert_array_equal(
            data["train_y"], [x["label"] for x in records["train"]]
        )
        np.testing.assert_array_equal(
            data["test_y"], [x["label"] for x in records["test"]]
        )
        np.testing.assert_array_equal(data["test_y"], held["labels"])
        np.testing.assert_array_equal(
            data["scenes"], [x["scene"] for x in records["test"]]
        )
        out = dict(train_y=data["train_y"], test_y=data["test_y"], refs=data["refs"])
        for i, l in enumerate(layers):
            for role in ("train", "normal", *CFG["standard_conditions"]):
                out[f"{role}_{i}"] = data[f"{role}__{l}"]
        for role in ("normal", *CFG["standard_conditions"]):
            out[f"{role}_prediction"] = held[
                "clean_pred" if role == "normal" else f"{role}_pred"
            ]
            out[f"{role}_logits"] = data[f"{role}__logits"]
            if role != "normal":
                out[f"{role}_success"] = held[f"{role}_success"]
        checks = {}
        cfg = yaml.safe_load((path.parent / "config.yaml").read_text(encoding="utf-8"))
        base = yaml.safe_load(
            (ROOT / cfg["baseline_runs"][model] / "config.yaml").read_text(
                encoding="utf-8"
            )
        )
        ck = (
            ROOT
            / "checkpoints/classifiers/mstar"
            / Path(base["checkpoints"][model]).name
        )
        assert sha256_file(ck) == scoreinfo["checkpoint_sha256"]
        payload = torch.load(ck, weights_only=True, map_location="cpu")
        validate_classifier_dataset(payload, ROOT / CFG["dataset_root"])
        device = torch.device("cuda")
        runner = (
            MstarClassifier(payload)
            .eval()
            .requires_grad_(False)
            .to(device, memory_format=torch.channels_last)
        )
        cache = ROOT / cfg["six_attacks"]["extra_cache"]
        binding = read(cache / "inputs.json")
        assert binding["samples"] == [
            {k: r[k] for k in ("id", "label", "path", "png_sha256")}
            for r in records["test"]
        ]
        assert binding["class_names"] == origin["classes"] == runner.classes
        for role in CFG["extended_conditions"]:
            folder = cache / model / role
            man = read(folder / "manifest.json")
            assert man["adv_sha256"] == audit["conditions"][role]["image_sha256"]
            imgs, _ = read_cache(
                folder, man, out["test_y"], model, scoreinfo["checkpoint_sha256"], role
            )
            # Capture the original classifier outputs and the same hooks. Pixel data stays read only.
            logits, ft = capture(
                runner,
                [Point(l, "existing") for l in layers],
                (
                    torch.from_numpy(imgs[i : i + CFG["batch_size"]].copy())
                    for i in range(0, len(imgs), CFG["batch_size"])
                ),
                device,
            )
            out[f"{role}_logits"] = logits
            out[f"{role}_prediction"] = held[f"{role}_pred"]
            out[f"{role}_success"] = held[f"{role}_success"]
            changed = logits.argmax(1) != out[f"{role}_prediction"]
            difference = (
                logits.max(1)
                - logits[np.arange(len(logits)), out[f"{role}_prediction"]]
            )
            checks[role] = dict(
                n_prediction_discrepancies=int(changed.sum()),
                max_logit_discrepancy=(
                    float(difference[changed].max()) if changed.any() else 0.0
                ),
            )
            assert checks[role]["max_logit_discrepancy"] < 0.05
            for i, arr in enumerate(ft):
                out[f"{role}_{i}"] = arr.numpy()
            print(model, role, checks[role], flush=True)
        np.savez_compressed(OUT / f"{model}_features.npz", **out)
        save(
            OUT / f"{model}_binding.json",
            dict(
                feature_source=str(SOURCE),
                archived_scores=scoreinfo,
                layers=layers,
                checks=checks,
            ),
        )


def main():
    records = metadata()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for model, caption in CFG["models"].items():
            target = OUT / f"{model}_features.npz"
            if target.is_file():
                continue
            prepare(model, caption, records)


if __name__ == "__main__":
    main()
