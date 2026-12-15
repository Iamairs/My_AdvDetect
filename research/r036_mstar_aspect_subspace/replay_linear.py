"""Replay the fixed aspect detector on the linear-rendering archived benchmark."""

from pathlib import Path

import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from evaluate_aspect import CFG, ROOT, Reference, pca_coordinates
from prepare_features import (
    MstarClassifier,
    capture,
    Point,
    read,
    read_header,
    save,
    sha256_file,
    validate_classifier_dataset,
)
from scripts.studies.mstar_render_comparison.evaluate import (
    calibrate_threshold,
    detection_metrics,
    empirical_tpr,
    find_archived_group,
    read_data,
)

SETTINGS = CFG["linear_replay"]
BENCHMARK = ROOT / SETTINGS["benchmark"]
DEST = ROOT / SETTINGS["output_dir"]


def metadata(root, groups):
    manifest = read(root / "conversion_manifest.json")
    mapped = {record["output"]: record for record in manifest["records"]}
    raw_root = Path(CFG["raw_root"])
    angle = {}
    scenes = {}
    for part, entries in groups.items():
        records = [mapped[row["path"]] for row in entries]
        scenes[part] = {rec["parent_scene"] for rec in records}
        values = []
        for rec, item in zip(records, entries, strict=True):
            raw = raw_root / rec["source"]
            assert rec["png_sha256"] == item["png_sha256"]
            assert rec["source_sha256"] == sha256_file(raw)
            header, *_ = read_header(raw)
            assert header["ParentScene"] == rec["parent_scene"]
            values.append(float(header["TargetAz"]) % 360)
        angle[part] = np.array(values)
    assert not scenes["normal"].intersection(scenes["train"] | scenes["cal"])
    return angle


def capture_part(model, taps, images, device):
    batch = SETTINGS["batch_size"]
    if torch.is_tensor(images):
        batches = images.split(batch)
    else:
        batches = (
            torch.from_numpy(images[i : i + batch].copy())
            for i in range(0, len(images), batch)
        )
    logits, features = capture(model, taps, batches, device)
    return logits.argmax(1), [f.numpy() for f in features]


def score_variants(library, coords, predictions, angle, conditions, seeds):
    roles = ["cal", "normal", *conditions]

    def project(role, mode):
        query_angle = angle["cal"] if role == "cal" else angle["normal"]
        return library.projection(coords[role], predictions[role], query_angle, mode)

    scores = {}
    for role in roles:
        result = project(role, "angle")
        scores[role] = {
            "Aspect-Subspace": result[:, 2],
            "Aspect-Distance": result[:, 0],
        }
        if seeds:
            scores[role]["Aspect-Orthogonal"] = result[:, 1]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        library.shuffled = {
            c: rng.permutation(angles) for c, angles in library.a.items()
        }
        library.neighborhood.cache_clear()
        dimension = coords["train"].shape[1]
        library.random_basis = np.linalg.qr(rng.normal(size=(dimension, library.rank)))[
            0
        ]
        for role in roles:
            matched = project(role, "angle")
            shuffled = project(role, "shuffled")
            scores[role].update(
                {
                    f"Aspect-RandomOrthogonal@{seed}": matched[:, 3],
                    f"Shuffle-Distance@{seed}": shuffled[:, 0],
                    f"Shuffle-Subspace@{seed}": shuffled[:, 2],
                }
            )
    library.neighborhood.cache_clear()
    return scores


def run(
    model_name,
    run_config,
    baseline,
    device,
    benchmark=None,
    destination=None,
    *,
    seeds=(),
    features_output=None,
):
    benchmark = BENCHMARK if benchmark is None else Path(benchmark)
    destination = DEST if destination is None else Path(destination)
    stage = benchmark / run_config["stage"]
    config = read(stage / "evaluation_config.json")
    assert config["model"] == model_name and config["variant"] == "linear"
    checkpoint = Path(config["checkpoint"])
    checkpoint_hash = sha256_file(checkpoint)
    root, classes, test, labels, test_rows = read_data({**config, "split": "test"})
    _, train_classes, train, train_labels, train_rows = read_data(
        {**config, "split": "train"}
    )
    _, val_classes, val, _, val_rows = read_data({**config, "split": "val"})
    assert classes == train_classes == val_classes
    cal_rows = read(stage / "split.json")["calibration"]
    assert [val_rows[x["id"]] for x in cal_rows] == cal_rows
    angle = metadata(root, {"train": train_rows, "cal": cal_rows, "normal": test_rows})
    dataset_hash = sha256_file(root / "conversion_manifest.json")
    saved_clean = np.load(stage / "clean_scores.npz")
    np.testing.assert_array_equal(saved_clean["labels"], labels.numpy())
    params = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_classifier_dataset(params, root)
    model = MstarClassifier(params).eval().requires_grad_(False).to(device)
    assert model.classes == classes
    taps = [Point(path, "fixed") for path in run_config["taps"]]
    data = {}
    predictions = {}
    conditions = config["conditions"]
    hashes = {}

    def add(role, imgs):
        pred, feature = capture_part(model, taps, imgs, device)
        predictions[role] = pred
        data.update({f"{role}_{i}": feat for i, feat in enumerate(feature)})

    add("train", train)
    add("cal", val[[x["id"] for x in cal_rows]])
    add("normal", test)
    np.testing.assert_array_equal(predictions["normal"], saved_clean["predictions"])
    for condition in conditions:
        pair, reason = find_archived_group(
            config, condition, dataset_hash, checkpoint_hash, classes, test_rows
        )
        if pair is None:
            raise ValueError(f"{model_name}/{condition}: {reason}")
        images, provenance = pair
        with np.load(provenance) as check:
            np.testing.assert_array_equal(check["sample_ids"], np.arange(len(labels)))
            np.testing.assert_array_equal(check["labels"], labels.numpy())
        hashes[condition] = read(images.with_name("manifest.json"))["adv_sha256"]
        add(condition, np.load(images, mmap_mode="r"))
        with np.load(stage / f"{condition}_scores.npz") as saved_attack:
            np.testing.assert_array_equal(
                predictions[condition], saved_attack["predictions"]
            )
        print(model_name, condition, flush=True)

    coords = pca_coordinates(
        data,
        np.arange(len(train_labels)),
        roles=["cal", "normal", *conditions],
    )
    if features_output is not None:
        feature_path = Path(features_output)
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        feature_archive = dict(coords)
        feature_archive.update(
            train_y=train_labels.numpy(),
            normal_y=labels.numpy(),
            train_angle=angle["train"],
            cal_angle=angle["cal"],
            normal_angle=angle["normal"],
            test_paths=np.array([row["path"] for row in test_rows]),
        )
        for role, prediction in predictions.items():
            feature_archive[f"{role}_prediction"] = prediction
        np.savez_compressed(feature_path, **feature_archive)
    library = Reference(coords["train"], train_labels.numpy(), angle["train"])
    scores = score_variants(library, coords, predictions, angle, conditions, seeds)
    y = labels.numpy()
    correct = predictions["normal"] == y
    rows = []
    stored = {}
    for method, cal_score in scores["cal"].items():
        calibration = calibrate_threshold(cal_score, config["target_fpr"])
        clean = scores["normal"][method]
        for role in conditions:
            adv = scores[role][method]
            success = correct & (predictions[role] != y)
            archived = baseline[baseline.condition == role]
            assert set(archived.num_successful_attacks) == {int(success.sum())}
            assert set(archived.num_clean_correct) == {int(correct.sum())}
            rows.append(
                dict(
                    backbone=model_name,
                    variant="linear",
                    condition=role,
                    method=method,
                    status="complete",
                    reason="",
                    tpr_all=float((adv > calibration["threshold"]).mean()),
                    tpr_at_empirical_test_fpr=empirical_tpr(
                        clean[correct], adv[success], config["target_fpr"]
                    ),
                    **detection_metrics(
                        clean,
                        adv,
                        predictions["normal"],
                        predictions[role],
                        y,
                        calibration,
                    ),
                )
            )
        stored.update(
            {f"{role}_{method}": values[method] for role, values in scores.items()}
        )
    np.savez_compressed(destination / f"{model_name}_scores.npz", **stored)
    save(
        destination / f"{model_name}_binding.json",
        dict(
            stage=run_config["stage"],
            dataset_sha256=dataset_hash,
            checkpoint_sha256=checkpoint_hash,
            taps=run_config["taps"],
            cache_sha256=hashes,
            cal=cal_rows,
        ),
    )
    return rows


def main(destination=DEST, seeds=(), *, benchmark=BENCHMARK, runs=SETTINGS["runs"]):
    destination.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(benchmark / "completed_detection.csv")
    table = table[(table.variant == "linear") & (table.status == "complete")]
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    with threadpool_limits(limits=2):
        for model_name, config in runs.items():
            base = table[table.backbone == model_name]
            results.extend(
                run(
                    model_name,
                    config,
                    base,
                    device,
                    benchmark=benchmark,
                    destination=destination,
                    seeds=seeds,
                )
            )
    replayed = pd.DataFrame(results)
    keys = ["backbone", "condition", "method"]
    archived = table.set_index(keys)
    existing = replayed.set_index(keys).index
    together = pd.concat(
        [archived[~archived.index.isin(existing)].reset_index(), replayed],
        ignore_index=True,
    )
    together.to_csv(destination / "逐攻击对比.csv", index=False, encoding="utf-8-sig")
    together.groupby(["backbone", "method"], as_index=False)[
        [
            "auroc_all_generated",
            "auroc_paper_protocol",
            "tpr_at_empirical_test_fpr",
            "clean_fpr",
            "tpr_on_successful_attacks",
        ]
    ].mean().to_csv(destination / "平均指标.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--ablation-extension", action="store_true")
    args = parser.parse_args()
    if args.ablation and args.ablation_extension:
        parser.error("choose one ablation run")
    if args.ablation_extension:
        ablation = CFG["linear_ablation"]
        extension = ablation["backbone_extension"]
        main(
            ROOT / extension["output_dir"],
            ablation["seeds"],
            benchmark=ROOT / extension["benchmark"],
            runs=extension["runs"],
        )
    elif args.ablation:
        ablation = CFG["linear_ablation"]
        main(ROOT / ablation["output_dir"], ablation["seeds"])
    else:
        main()
