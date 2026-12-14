"""Compare loss of low-amplitude pixels in native-size BTR60 displays."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/studies/mstar_btr60_render_audit.yaml"


def load_dataset_module(name):
    # Load these standalone files without importing the CIFAR/PyTorch package.
    path = ROOT / "src" / "advdetect" / "datasets" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


display = load_dataset_module("mstar_display")
phoenix = load_dataset_module("phoenix")


def to_png_values(gray):
    return np.rint(255 * gray).astype(np.uint8)


def angle_distance(first, second):
    return np.abs((first - second + 180) % 360 - 180)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_grid(output, dark, pairs, renders, masks, rows):
    tile_size = 128
    tile_step = 140
    group_width = 4 * tile_step - 12
    group_x = [28, 28 + group_width + 40]
    row_step = 162
    first_y = 160
    width = group_x[1] + group_width + 28
    height = first_y + 4 * row_step + 32
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_dir = Path("C:/Windows/Fonts")
    fonts = {
        name: ImageFont.truetype(str(font_dir / font), size)
        for name, font, size in (
            ("title", "msyhbd.ttc", 30),
            ("section", "msyhbd.ttc", 21),
            ("column", "msyh.ttc", 17),
            ("body", "msyh.ttc", 15),
        )
    }
    ink, dim, divider = "#14212d", "#435668", "#d4dee5"
    draw.text((28, 17), "MSTAR BTR60｜三种灰度映射对照", font=fonts["title"], fill=ink)
    draw.text(
        (28, 62), "每格 128 × 128 像素，保留切片原尺寸。蓝色为同一原始幅度规则圈出的统计暗区。",
        font=fonts["body"], fill=dim,
    )
    labels = ["线性", "平方根（v3）", "dB（v2）", "暗区范围"]
    draw.line((group_x[1] - 20, 99, group_x[1] - 20, height - 30), fill=divider)
    for x0, section, examples in zip(group_x, ("偏暗样本", "普通对照"), (dark, pairs)):
        draw.text((x0, 96), section, font=fonts["section"], fill=ink)
        for col, label in enumerate(labels):
            x = x0 + col * tile_step + tile_size // 2
            draw.text((x, 137), label, font=fonts["column"], fill=ink, anchor="mm")
        for row, i in enumerate(examples):
            y = first_y + row * row_step
            panels = [Image.fromarray(renders[i][key]) for key in ("linear", "sqrt", "db")]
            overlay = np.array(panels[1].convert("RGB"))
            mask = masks[i]
            overlay[mask] = np.rint(0.47 * overlay[mask] + 0.53 * np.array([56, 155, 227]))
            panels.append(Image.fromarray(overlay))
            for col, panel in enumerate(panels):
                canvas.paste(panel, (x0 + col * tile_step, y))
            item = rows[i]
            coverage = 100 * item["dark_pixels"] / item["pixels"]
            caption = f'{item["file"]}    方位 {item["target_azimuth_deg"]:.1f}°    暗区 {coverage:.1f}%'
            draw.text((x0, y + tile_size + 5), caption, font=fonts["body"], fill=dim)
    canvas.save(output / "btr60_render_comparison.png", optimize=True)


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    output = ROOT / cfg["output"]
    output.mkdir(parents=True, exist_ok=True)
    sqrt_bounds = cfg["sqrt_and_linear_bounds"]
    db_bounds = cfg["db_bounds"]
    files = sorted((ROOT / cfg["source_soc"] / cfg["source_subset"]).glob("*.003"))
    assert files, "No BTR60 input files found"
    azimuths = np.array([float(phoenix.read_header(path)[0]["TargetAz"]) for path in files])
    raw = [phoenix.read_display_amplitude(path) for path in files]
    assert all(image.shape == (128, 128) for image in raw)
    local = np.stack([median_filter(img, size=cfg["dark_region_window"]) for img in raw])
    cutoff = float(np.quantile(local, cfg["dark_region_pooled_quantile"]))
    masks = local <= cutoff
    coverage = masks.sum(axis=(1, 2))

    by_name = {path.name: i for i, path in enumerate(files)}
    dark = [by_name[name] for name in cfg["reference_examples"]]
    wanted = len(dark) + cfg["additional_dark_examples"]
    for i in np.argsort(-coverage, kind="stable"):
        if len(dark) == wanted:
            break
        if np.all(angle_distance(azimuths[i], azimuths[dark]) >= cfg["additional_min_angle_gap"]):
            dark.append(int(i))
    assert len(dark) == wanted
    low, high = np.quantile(coverage, cfg["control_coverage_quantiles"])
    controls = np.flatnonzero((coverage >= low) & (coverage <= high))
    controls = controls[~np.isin(controls, dark)]
    _, cols = linear_sum_assignment(angle_distance(azimuths[dark, None], azimuths[controls]))
    pairs = controls[cols].tolist()
    assert len(pairs) == len(dark)

    rows = []
    renders = {}
    selected = set(dark + pairs)
    v3_native_dir = ROOT / cfg["v3_png_root"] / cfg["source_subset"]
    assert {path.stem for path in files} == {path.stem for path in v3_native_dir.glob("*.png")}
    for i, (path, magnitude, mask) in enumerate(zip(files, raw, masks)):
        valid_positive = magnitude > 0
        gray = {
            "linear": np.clip(magnitude / sqrt_bounds[1], 0, 1),
            "sqrt": display.amplitude_to_gray(magnitude, sqrt_bounds, display.SQRT),
            "db": display.amplitude_to_gray(magnitude, db_bounds, display.DB),
        }
        row = {
            "file": path.name,
            "group": "dark" if i in dark else "control" if i in pairs else "",
            "target_azimuth_deg": float(azimuths[i]),
            "pixels": magnitude.size,
            "dark_pixels": int(mask.sum()),
            "original_zero_in_dark": int((mask & ~valid_positive).sum()),
            "original_zero_full": int((~valid_positive).sum()),
        }
        arrays = {}
        for name, values in gray.items():
            pixels = to_png_values(values)
            arrays[name] = pixels
            if name == "sqrt":
                with Image.open(v3_native_dir / (path.stem + ".png")) as stored:
                    assert np.array_equal(np.asarray(stored), pixels), path.name
            zero = pixels == 0
            if i in selected:
                destination = output / "native_png" / path.stem / f"{name}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(destination, optimize=True)
                with Image.open(destination) as reopened:
                    assert reopened.mode == "L" and np.array_equal(np.asarray(reopened), pixels)
            assert np.all(zero[~valid_positive])
            row[f"{name}_added_zero_in_dark"] = int((zero & valid_positive & mask).sum())
            row[f"{name}_added_zero_full"] = int((zero & valid_positive).sum())
            row[f"{name}_positive_clipped_in_dark"] = int(((values == 0) & valid_positive & mask).sum())
            row[f"{name}_saturated_white_full"] = int((pixels == 255).sum())
        if i in selected:
            renders[i] = arrays
        rows.append(row)

    chosen = [rows[i] for i in dark + pairs]
    write_rows(output / "selected_counts.csv", chosen)
    write_rows(output / "all_btr60_counts.csv", rows)
    make_grid(output, dark, pairs, renders, masks, rows)
    details = {
        "n": len(rows),
        "dark_cutoff": cutoff,
        "median_control_coverage_bounds_pixels": [float(low), float(high)],
        "db_bounds": db_bounds,
        "sqrt_and_linear_bounds": sqrt_bounds,
        "v3_native_png_agreements": len(rows),
        "pair_angle_differences": angle_distance(azimuths[dark], azimuths[pairs]).tolist(),
        "selected_source_sha256": {
            files[i].name: hashlib.sha256(files[i].read_bytes()).hexdigest()
            for i in dark + pairs
        },
    }
    (output / "audit.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=2))
    for name, group in [
        ("dark", chosen[:len(dark)]),
        ("control", chosen[len(dark):]),
        ("all", rows),
    ]:
        columns = ["dark_pixels", "original_zero_in_dark"] + [
            f"{method}_added_zero_in_dark" for method in ("linear", "sqrt", "db")
        ]
        print(name, "n =", len(group), {key: sum(row[key] for row in group) for key in columns})


if __name__ == "__main__":
    main()
