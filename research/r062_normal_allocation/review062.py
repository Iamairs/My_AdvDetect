"""Reconcile saved, normal-only ResNet18 responses. No model inference or fitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def expect(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def check_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    expect(actual == expected, f"File identity mismatch: {path}")
    return path


def pixels_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def load_normal(config):
    files = {k: check_file(ROOT / config[k], sha) for k, sha in config["sha256"].items()}
    split = yaml.safe_load(read(files["split"]))
    regions = yaml.safe_load(read(files["regions"]))
    full = json.loads(read(files["full"].with_suffix(".json")))
    part = json.loads(read(files["partial"].parent / "decision.json"))
    fit = json.loads(read(files["linear"].parent / "manifest.json"))
    hashes = config["sha256"]
    expect(full["tag"] == "dev" and full["sha256"] == hashes["full"], "Wrong full split")
    expect(part["responses"] == hashes["partial"] and fit["reference"] == hashes["linear"],
           "Wrong partial outputs or ridge coefficients")
    expect(part["code"]["protocol.yaml"] == hashes["regions"], "Changed region definitions")
    expect(full["classifier"] == fit["classifier"] == part["weight"] == hashes["weights"],
           "Different classifiers")
    expect(full["dataset"] == fit["dataset"] == split["manifest"], "Different data versions")
    base = ROOT / split["data"]
    manifest = json.loads(read(check_file(base / "conversion_manifest.json", split["manifest"])))
    names = sorted(manifest["class_to_index"], key=manifest["class_to_index"].get)
    src = sorted((r for r in manifest["records"] if r["model_split"] != "test"),
                 key=lambda r: r["output"])
    cfg = split["source"]
    scenes = np.unique([r["parent_scene"] for r in src])
    dev = set(np.random.default_rng(cfg["seed"]).permutation(scenes)[:cfg["dev_scenes"]])
    rows = [r for r in src if r["parent_scene"] in dev]
    expect(all(int(r["depression_degrees"]) == 17 for r in rows), "Non-source data")
    chips = []
    for r in rows:
        with Image.open(check_file(base / r["output"], r["png_sha256"])) as im:
            chips.append(np.asarray(im.convert("L")))
    pixels = np.stack(chips).astype(np.float32)[:, None] / 255
    expect(pixels_digest(pixels) == full["pixels"], "Wrong full pixel array")
    with np.load(files["partial"], allow_pickle=False) as a:
        data = {k: a[k] for k in ("ids", "scene", "z0", "target", "mean", "alt_mean", "features")}
    idx = data["ids"]
    expect(len(idx) == len(set(idx)) == regions["data"]["dev"], "Bad subset")
    expect(idx.tolist() == part["data"]["ids"] and np.all((idx >= 0) & (idx < len(rows))),
           "Bad development indices")
    expect(pixels_digest(pixels[idx]) == part["data"]["pixels"], "Wrong subset pixels")
    expect(not set(data["scene"]).intersection(fit["train"]["scene"]), "Development overlap")
    with np.load(files["full"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["scene"], [r["parent_scene"] for r in rows])
        np.testing.assert_array_equal(z["label"], [names.index(r["class"]) for r in rows])
        np.testing.assert_array_equal(data["scene"], z["scene"][idx])
        np.testing.assert_array_equal(data["scene"], part["data"]["scene"])
        data.update(full=z["z"][idx].astype(float), labels=z["label"][idx])
    with np.load(files["linear"], allow_pickle=False) as ref:
        h = (data["features"] - ref["offset"]) / ref["scale"]
        data["ridge"] = h @ ref["beta"] + ref["bias"]
    data["pixels"] = pixels[idx]
    return data, names


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def contrast(x):
    return center(x[:, 0] - x[:, 1])


def win_counts(values):
    return {"wins": int(np.sum(values > 0)), "ties": int(np.sum(values == 0)),
            "n": int(values.size)}


def pairing(pred, observed, i, j):
    # Matched minus crossed inner products. This also equals half the reduction
    # in squared error when using the correct rather than the crossed assignment.
    margin = ((pred[i] - pred[j]) * (observed[i] - observed[j])).sum(axis=1)
    def error(q, y):
        return np.sum((q - y) ** 2, axis=1)

    reduction = (error(pred[i], observed[j]) + error(pred[j], observed[i])
                 - error(pred[i], observed[i]) - error(pred[j], observed[j]))
    np.testing.assert_allclose(2 * margin, reduction, atol=1e-11, rtol=1e-10)
    return margin


def summarize(data, names, config):
    idx, scenes, labels = (data[k] for k in ("ids", "scene", "labels"))
    initial, final, t = (data[k] for k in ("z0", "full", "target"))
    states = np.stack([initial, initial + t[:, 0], initial + t[:, 1], final], axis=1)
    expect(np.isfinite(states).all(), "Nonfinite score")
    all_correct = np.all(states.argmax(axis=-1) == labels[:, None], axis=1)
    delta = final - initial
    top = delta.argmax(axis=1)
    expect(np.all(np.sort(delta, axis=1)[:, -1] > np.sort(delta, axis=1)[:, -2]), "Tie")
    by_scene = np.unique(scenes, return_index=True)[1]
    expect(np.all(idx[1:] > idx[:-1]), "First per scene must use lowest development index")
    obs = contrast(t)
    other = scenes[:, None] != scenes[None, :]
    expect(np.all(other.any(axis=1)), "Need more than one scene")
    template = (other @ obs) / other.sum(axis=1, keepdims=True)
    i, j = np.where(np.triu(other & (labels[:, None] == labels[None, :]), 1))
    involved = np.unique(np.r_[i, j])
    answers = {k: pairing(contrast(data[k]), obs, i, j)
               for k in ("ridge", "mean", "alt_mean")}
    # A predictor using the same position template for both images must tie.
    for key in answers:
        np.testing.assert_allclose(pairing(contrast(data[key]) + obs.mean(0), obs, i, j),
                                   answers[key], atol=1e-11)
    expect(not np.any(pairing(np.broadcast_to(obs.mean(0), obs.shape), obs, i, j)),
           "Common template did not cancel")
    k, h = (names.index(name) for name in config["example_pair"])
    examples = {}
    for image_id in config["example_ids"]:
        row = idx.tolist().index(image_id)
        examples[str(image_id)] = {"vehicle": names[labels[row]], "scene": str(scenes[row]),
                              "full": float(delta[row, k] - delta[row, h]),
                              "A_B": (t[row, :, k] - t[row, :, h]).tolist()}
    total = np.linalg.norm(center(delta), axis=1)
    expect((total > 0).all(), "Zero total change")
    curvature = np.linalg.norm(center(t.sum(axis=1) - delta), axis=1) / total
    return {
        "images": len(idx), "scenes": len(by_scene),
        "all_four_correct": int(all_correct.sum()),
        "largest_increase": {name: {"all": int(np.sum(top == c)),
                                    "other_true_class": int(np.sum((top == c) & (labels != c))),
                                    "one_per_scene": int(np.sum(top[by_scene] == c))}
                             for c, name in enumerate(names) if np.any(top == c)},
        "median_relative_nonadditivity": float(np.median(curvature)),
        "leave_scene_out_template": win_counts((template * obs).sum(axis=1)),
        "pairs": {"images": len(involved), "scenes": len(np.unique(scenes[involved])),
                  "classes": len(np.unique(labels[involved])),
                  "counts": {k: win_counts(v) for k, v in answers.items()}},
        "examples": examples, "example_classes": config["example_pair"],
        "comparisons": [{"ids": [int(idx[x]), int(idx[y])],
                         **{k: float(v[p]) for k, v in answers.items()}}
                        for p, (x, y) in enumerate(zip(i, j))],
    }


def main():
    config = yaml.safe_load(read(HERE / "protocol.yaml"))
    data, names = load_normal(config)
    result = summarize(data, names, config)
    result["inputs"] = config["sha256"]
    out = ROOT / config["output"] / "review.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if out.exists():
        expect(json.loads(read(out)) == result, "Different review exists. Preserve it.")
    else:
        out.write_text(payload, encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("comparisons", "inputs")},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
