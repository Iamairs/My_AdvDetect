"""Extend the archived defensive scores on already saved held-out images."""

from pathlib import Path

import numpy as np
import torch

from evaluate_aspect import CFG, OUT, ROOT, ROLES
from prepare_features import (
    MstarClassifier,
    read,
    read_cache,
    save,
    sha256_file,
    validate_classifier_dataset,
)
from research.r026_paper_detectors.mstar_paper_detectors import (
    AVCDShiftScore,
    JADDetector,
    score_batches,
)


def archive_configuration(
    method, model, published, old, audit, source_config, metadata
):
    record = read(published / f"{model}_configuration.json")
    split_path = ROOT / source_config["baseline_runs"][model] / "split_manifest.json"
    manifest = read(split_path)
    if (
        record["checkpoint_sha256"] != audit["checkpoint_sha256"]
        or record["split_sha256"] != sha256_file(split_path)
        or manifest["test"] != metadata["samples"]
    ):
        raise ValueError(f"{model} {method}: archived score binding differs")
    np.testing.assert_array_equal(
        old["labels"], [row["label"] for row in manifest["test"]]
    )
    return record


def make_avcd(runner, config, model, folder, state):
    scorer = AVCDShiftScore(runner, config, model)
    with np.load(folder / f"{model}_mixture.npz") as mixture:
        scorer.distribution.weights_ = mixture["weights"]
        scorer.distribution.means_ = mixture["means"]
        scorer.distribution.covariances_ = mixture["covariances"]
        scorer.distribution.precisions_cholesky_ = 1 / np.sqrt(mixture["covariances"])
    scorer.mean, scorer.std = state["mean"], state["std"]
    return scorer


def batches(images):
    batch_size = CFG["batch_size"]
    for start in range(0, len(images), batch_size):
        yield torch.from_numpy(images[start : start + batch_size].copy())


def main():
    from prepare_features import SPEC
    import yaml

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = ["jad", "avcd"]
    for model, caption in CFG["models"].items():
        target = OUT / f"{model}_extended_paper_scores.npz"
        if target.is_file():
            continue
        binding = SPEC["models"][caption]
        audit = read(ROOT / binding["audit"])
        source_config = yaml.safe_load(
            (ROOT / binding["file"])
            .with_name("config.yaml")
            .read_text(encoding="utf-8")
        )
        base = ROOT / source_config["baseline_runs"][model]
        base_config = yaml.safe_load((base / "config.yaml").read_text(encoding="utf-8"))
        ckpt = (
            ROOT
            / "checkpoints/classifiers/mstar"
            / Path(base_config["checkpoints"][model]).name
        )
        if sha256_file(ckpt) != binding["checkpoint_sha256"]:
            raise ValueError(f"{model}: checkpoint differs")
        payload = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        validate_classifier_dataset(payload, ROOT / CFG["dataset_root"])
        runner = (
            MstarClassifier(payload)
            .eval()
            .requires_grad_(False)
            .to(device, memory_format=torch.channels_last)
        )
        standard = ROOT / base_config["evaluation_cache"]
        extended = ROOT / source_config["six_attacks"]["extra_cache"]
        metadata = read(standard / "inputs.json")
        if metadata["samples"] != read(extended / "inputs.json")["samples"]:
            raise ValueError(f"{model}: cache rows differ")
        labels = np.array([row["label"] for row in metadata["samples"]])
        columns = {}
        scorers = {}
        for method in methods:
            published = ROOT / CFG["comparison_archives"][method]
            with np.load(published / f"{model}_scores.npz") as old:
                record = archive_configuration(
                    method, model, published, old, audit, source_config, metadata
                )
                if ROOT / record["evaluation_cache"] != standard:
                    raise ValueError(f"{model}: archived score cache differs")
                columns.update(
                    {
                        f"{method}_{label}": old[label]
                        for label in ("clean", *CFG["standard_conditions"])
                    }
                )
            state = record["detector"]
            if method == "jad":
                scorers[method] = JADDetector(runner, state, device)
                scorers[method].restore(state)
            else:
                settings = yaml.safe_load(
                    (published / "config.yaml").read_text(encoding="utf-8")
                )["avcd"]
                scorers[method] = make_avcd(runner, settings, model, published, state)
        checks = {}
        for r in ROLES[1:]:
            root = standard if r in CFG["standard_conditions"] else extended
            folder = root / model / r
            manifest = read(folder / "manifest.json")
            if manifest["adv_sha256"] != audit["conditions"][r]["image_sha256"]:
                raise ValueError(f"{model} {r}: image digest differs")
            if root == standard:
                if r != CFG["standard_conditions"][0]:
                    continue
                images = np.load(
                    folder / "adv_images.npy", mmap_mode="r", allow_pickle=False
                )
                for method, scorer in scorers.items():
                    scored = score_batches(scorer, batches(images[:64]), device)
                    old = columns[f"{method}_{r}"][:64]
                    checks[method] = float(np.max(np.abs(scored - old)))
                    np.testing.assert_allclose(scored, old, rtol=0.005, atol=0.005)
                print(model, "archive check", checks, flush=True)
                continue
            images, _ = read_cache(
                folder, manifest, labels, model, binding["checkpoint_sha256"], r
            )
            for method, scorer in scorers.items():
                columns[f"{method}_{r}"] = score_batches(
                    scorer, batches(images), device
                )
            print(model, r, "done", flush=True)
        np.savez_compressed(target, **columns)
        save(
            OUT / f"{model}_extended_paper_binding.json",
            dict(
                checkpoint_sha256=binding["checkpoint_sha256"],
                samples=len(labels),
                archive_replay_max_abs_error=checks,
                image_digests={
                    c: v["image_sha256"] for c, v in audit["conditions"].items()
                },
            ),
        )


if __name__ == "__main__":
    main()
