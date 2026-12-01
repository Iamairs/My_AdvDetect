from __future__ import annotations

import argparse
import json
import math
import random
import hashlib
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from advdetect.datasets.phoenix import DISPLAY_LAYOUT, read_display_amplitude, read_header
from advdetect.datasets.mstar_display import DB, SQRT, amplitude_to_gray
from advdetect.utils.config import resolve_path

SUPPORTED_SPLITS = ("train", "test")


class Chip(NamedTuple):
    source: Path
    split: str
    label: str
    rows: int
    cols: int
    header_length: int
    depression: str
    target_type: str
    parent_scene: str
    target_serial: str


def index_chips(raw_root: Path) -> list[Chip]:
    chips: list[Chip] = []
    for split in SUPPORTED_SPLITS:
        split_root = raw_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Expected official split directory: {split_root}")
        for class_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            for path in sorted(p for p in class_dir.iterdir() if p.is_file()):
                header, rows, cols, header_length = read_header(path)
                chips.append(
                    Chip(
                        source=path,
                        split=split,
                        label=class_dir.name,
                        rows=rows,
                        cols=cols,
                        header_length=header_length,
                        depression=header.get("DesiredDepression", "unknown"),
                        target_type=header.get("TargetType", "unknown"),
                        parent_scene=header.get("ParentScene", "unknown"),
                        target_serial=header.get("TargetSerNum", "unknown"),
                    )
                )
    if not chips:
        raise ValueError(f"No MSTAR .000 chips found under {raw_root}")
    return chips


def split_training_chips(
    chips: list[Chip], fraction: float, seed: int
) -> tuple[list[Chip], list[Chip]]:
    rng = random.Random(seed)
    by_class: dict[str, list[Chip]] = {}
    for chip in chips:
        if chip.split == "train":
            by_class.setdefault(chip.label, []).append(chip)
    fit: list[Chip] = []
    validation: list[Chip] = []
    for label in sorted(by_class):
        group = sorted(by_class[label], key=lambda item: item.source.name)
        rng.shuffle(group)
        n_validation = max(1, round(len(group) * fraction))
        validation.extend(group[:n_validation])
        fit.extend(group[n_validation:])
    return sorted(fit, key=lambda x: (x.label, x.source.name)), sorted(
        validation, key=lambda x: (x.label, x.source.name)
    )


def read_amplitude(chip: Chip) -> np.ndarray:
    # MAT-compatible dimensions are (cols, rows), not (rows, cols, order=F).
    # The latter silently tears non-square images despite preserving byte count.
    return read_display_amplitude(chip.source)


def fit_display_range(
    fit_chips: list[Chip], lower_percentile: float, upper_percentile: float,
    samples_per_chip: int, seed: int, representation: str = DB,
) -> tuple[float, float]:
    if representation not in (DB, SQRT):
        raise ValueError(f"Unsupported display representation: {representation}")
    if representation == SQRT and lower_percentile != 0:
        raise ValueError("sqrt_amplitude uses zero lower bound; set lower_percentile=0")
    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("Invalid display percentiles")
    if samples_per_chip <= 0:
        raise ValueError("sample_pixels_per_training_chip must be positive")
    rng = np.random.default_rng(seed)
    samples: list[np.ndarray] = []
    for chip in fit_chips:
        amplitude = read_amplitude(chip)
        values = 20.0 * np.log10(np.maximum(amplitude, 1e-12)) if representation == DB else amplitude
        flat = values.reshape(-1)
        take = min(samples_per_chip, flat.size)
        indices = rng.choice(flat.size, size=take, replace=False)
        samples.append(flat[indices])
    values = np.concatenate(samples)
    low, high = np.percentile(values, [lower_percentile, upper_percentile])
    if representation == SQRT:
        low = 0.0
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        raise ValueError(f"Invalid fitted display range: {low}, {high}")
    return float(low), float(high)


def convert_chip(chip: Chip, output: Path, bounds: tuple[float, float], image_size: int,
                 representation: str = DB) -> dict:
    amplitude = read_amplitude(chip)
    values = 20.0 * np.log10(np.maximum(amplitude, 1e-12)) if representation == DB else amplitude
    low, high = bounds
    gray = np.rint(amplitude_to_gray(amplitude, bounds, representation) * 255.0).astype(np.uint8)
    image = Image.fromarray(gray)
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", optimize=True)
    return {"display_rows": amplitude.shape[0], "display_cols": amplitude.shape[1],
            "amplitude_min": float(amplitude.min()), "amplitude_max": float(amplitude.max()),
            "zero_amplitude_pixels": int((amplitude == 0).sum()),
            "below_display_floor_fraction": float((values <= low).mean()),
            "above_display_ceiling_fraction": float((values >= high).mean()),
            "source_sha256": hashlib.sha256(chip.source.read_bytes()).hexdigest(),
            "png_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def relative_source(chip: Chip, raw_root: Path) -> str:
    return chip.source.relative_to(raw_root).as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert calibrated Phoenix amplitude chips to grayscale PNGs.")
    parser.add_argument("--config", default="configs/models/mstar/mstar_resnet18.yaml")
    parser.add_argument("--force", action="store_true", help="Replace only the converted MSTAR output directory.")
    args = parser.parse_args()
    config_path = resolve_path(args.config)
    config: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo_root = ROOT
    dataset_cfg = config["dataset"]
    raw_root = resolve_path(dataset_cfg["raw_root"])
    converted_root = resolve_path(dataset_cfg["converted_root"])
    if dataset_cfg.get("format_version") != 2 or dataset_cfg.get("decoder_layout") != DISPLAY_LAYOUT:
        raise ValueError("New conversions require the explicit v2 decoder configuration; use configs/models/mstar/mstar_resnet18.yaml")
    if converted_root == (repo_root / "data" / "mstar_soc_gray_verified").resolve():
        raise ValueError("The retracted v1 dataset is an immutable historical artifact; choose a new v2 output directory")
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    if converted_root.exists():
        if not args.force:
            raise FileExistsError(
                f"Converted dataset already exists: {converted_root}; inspect it or pass --force to replace it"
            )
        if converted_root.parent != (repo_root / "data").resolve():
            raise ValueError(f"Refusing --force outside project data/: {converted_root}")
        import shutil

        shutil.rmtree(converted_root)

    print(f"Indexing source: {raw_root}", flush=True)
    chips = index_chips(raw_root)
    fit_chips, validation_chips = split_training_chips(
        chips, float(dataset_cfg["validation_fraction"]), int(dataset_cfg["split_seed"])
    )
    test_chips = [chip for chip in chips if chip.split == "test"]
    mapping = {id(chip): "train" for chip in fit_chips}
    mapping.update({id(chip): "val" for chip in validation_chips})
    mapping.update({id(chip): "test" for chip in test_chips})

    gray_cfg = dataset_cfg["gray_mapping"]
    representation = gray_cfg["representation"]
    bounds = fit_display_range(
        fit_chips,
        float(gray_cfg["lower_percentile"]),
        float(gray_cfg["upper_percentile"]),
        int(gray_cfg["sample_pixels_per_training_chip"]),
        int(dataset_cfg["split_seed"]),
        representation,
    )
    image_size = int(dataset_cfg["image_size"])
    print(
        f"Fitted {representation} display range on {len(fit_chips)} fit chips: "
        f"{bounds[0]:.10g} to {bounds[1]:.10g}",
        flush=True,
    )

    manifest_path = converted_root / "conversion_manifest.json"
    converted_root.mkdir(parents=True, exist_ok=True)
    (converted_root / "DATASET_STATUS.json").write_text(json.dumps({"status": "building"}), encoding="utf-8")
    records: list[dict[str, Any]] = []
    total = len(chips)
    for index, chip in enumerate(chips, start=1):
        destination_split = mapping[id(chip)]
        relative_output = Path(destination_split) / chip.label / f"{chip.source.stem}.png"
        output = converted_root / relative_output
        statistics = convert_chip(chip, output, bounds, image_size, representation)
        records.append(
            {
                "source": relative_source(chip, raw_root),
                "output": relative_output.as_posix(),
                "class": chip.label,
                "source_split": chip.split,
                "model_split": destination_split,
                "rows": chip.rows,
                "cols": chip.cols,
                "depression_degrees": chip.depression,
                "target_type": chip.target_type,
                "parent_scene": chip.parent_scene,
                "target_serial": chip.target_serial,
                **statistics,
            }
        )
        if index % 500 == 0 or index == total:
            print(f"Converted {index}/{total}", flush=True)

    class_names = sorted({chip.label for chip in chips})
    payload = {
        "format": "MSTAR Phoenix calibrated amplitude plane to 8-bit grayscale PNG",
        "format_version": 2,
        "dataset_version": dataset_cfg["dataset_version"],
        "decoder_layout": DISPLAY_LAYOUT,
        "source_axes": "native amplitude shape=(NumberOfRows,NumberOfColumns), row-major",
        "display_axes": "explicit native transpose; shape=(NumberOfColumns,NumberOfRows), matching SOC MAT Img",
        "raw_root": str(raw_root),
        "raw_file_count": total,
        "class_names": class_names,
        "class_to_index": {name: index for index, name in enumerate(class_names)},
        "image_size": image_size,
        "resize": "Pillow LANCZOS square resize",
        "gray_representation": representation,
        "gray_mapping_config": gray_cfg,
        "display_bounds": list(bounds),
        "display_bounds_units": "dB" if representation == DB else "amplitude",
        "pixel_transform": (
            "first magnitude plane row-major (rows,cols), explicit transpose for MAT-compatible display; "
            + ("dB=20*log10(max(amplitude,1e-12)); clip((dB-L)/(H-L),0,1)"
               if representation == DB else "sqrt(clip(amplitude/A,0,1)); A=training-only sampled amplitude upper percentile; lower bound=0")
            + "; round to uint8 then resize; no per-image or per-class rescaling"
        ),
        "endianness": "two big-endian float32 planes; only first magnitude plane is used; validated against PhoenixSigSize for every source file",
        "invalid_pixel_policy": "reject nonfinite or negative magnitude; retain valid zeros and low-return/shadow regions; no inpainting, per-class normalization or target recentering",
        "converter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "decoder_sha256": hashlib.sha256((ROOT / "src/advdetect/datasets/phoenix.py").read_bytes()).hexdigest(),
        "display_transform_sha256": hashlib.sha256((ROOT / "src/advdetect/datasets/mstar_display.py").read_bytes()).hexdigest(),
        "display_clip_percentiles": [gray_cfg["lower_percentile"], gray_cfg["upper_percentile"]],
        "display_range_fit_scope": "only the stratified model train split; official test excluded",
        "split_seed": dataset_cfg["split_seed"],
        "validation_fraction": dataset_cfg["validation_fraction"],
        "counts": {
            split: sum(1 for record in records if record["model_split"] == split)
            for split in ("train", "val", "test")
        },
        "records": records,
    }
    payload["display_clip_db" if representation == DB else "display_clip_amplitude"] = list(bounds)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: value for key, value in payload.items() if key != "records"}
    (converted_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (converted_root / "DATASET_STATUS.json").write_text(json.dumps({
        "status": "ready", "dataset_version": dataset_cfg["dataset_version"],
        "conversion_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["counts"], ensure_ascii=False), flush=True)
    print(f"Wrote grayscale dataset and manifests under {converted_root}", flush=True)


if __name__ == "__main__":
    main()
