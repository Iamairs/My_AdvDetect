"""Run frozen four-backbone adaptive checks with checkpointed witness caches."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "research/r036_mstar_aspect_subspace")]

from advdetect.attacks import build_attack
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.artifacts import seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path
from research.r037_aspect_adaptive.core import joint_attack, evaluate
from research.r037_aspect_adaptive.prepare import prepare, read
from research.r037_aspect_adaptive.report import metrics, write_report
from scripts.studies.mstar_render_comparison.evaluate import find_archived_group
from scripts.studies.mstar_render_comparison.run import write_json


def save_pack(path, result, ids, local=None):
    temporary = path.with_suffix(".tmp")
    values = {key: result[key] for key in ("images", "scores", "predictions", "linf", "tags")}
    values["ids"] = np.asarray(ids)
    if local is not None:
        values["positions"] = np.asarray(local)
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)
    write_json(path.with_suffix(".json"), {
        key: result[key] for key in ("events", "gradient_images", "seconds")
    } | {"sha256": sha256_file(path), "verification_version": 2,
         "verification_core_sha256": sha256_file(Path(__file__).with_name("core.py"))})


def verified(path, ids, detector=None, bins=None, tau=None):
    if not path.is_file() or not path.with_suffix(".json").is_file():
        return False
    metadata = read(path.with_suffix(".json"))
    assert sha256_file(path) == metadata["sha256"]
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["ids"], ids)
        core_hash = sha256_file(Path(__file__).with_name("core.py"))
        if (metadata.get("verification_version", 1) >= 2
                and metadata.get("verification_core_sha256") == core_hash):
            return True
        values = {key: saved[key].copy() for key in saved.files}
    if detector is None:
        raise ValueError("Legacy batch requires a full-batch detector rescore")
    previous_predictions, previous_scores = values["predictions"], values["scores"]
    predicted, scores = evaluate(detector, torch.from_numpy(values["images"]), bins, len(ids))
    flips = int(np.count_nonzero((scores <= tau) != (previous_scores <= tau)))
    metadata["legacy_verification"] = {
        "previous_sha256": metadata["sha256"],
        "max_score_change": float(np.max(np.abs(scores - previous_scores))),
        "prediction_changes": int(np.count_nonzero(predicted != previous_predictions)),
        "acceptance_changes": flips,
    }
    values.update(predictions=predicted, scores=scores)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)
    metadata.update(sha256=sha256_file(path), verification_version=2, verification_core_sha256=core_hash)
    write_json(path.with_suffix(".json"), metadata)
    if flips:
        print(f"RECHECK {path.name}: {flips} threshold decisions updated from actual scores", flush=True)
    return True


def split_data(config, output):
    first = next(iter(config["models"].values()))
    binding = read(resolve_path(first["binding"]))
    stage = resolve_path(first["benchmark"]) / binding["stage"]
    origin = read(stage / "evaluation_config.json")
    dataset = resolve_path(origin["dataset_root"])
    manifest = read(dataset / "conversion_manifest.json")
    rows = sorted((r for r in manifest["records"] if r["model_split"] == "test"), key=lambda r: r["output"])
    labels = np.array([manifest["class_to_index"][r["class"]] for r in rows])
    rng = np.random.default_rng(config["seed"])
    calibration, screen, remaining = [], [], []
    for label in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == label))
        n, m = config["calibration_per_class"], config["screen_per_class"]
        calibration.extend(ids[:n].tolist())
        screen.extend(ids[n:n + m].tolist())
        remaining.extend(ids[n + m:].tolist())
    rng.shuffle(screen)
    rng.shuffle(remaining)
    result = {"calibration15_ids": calibration, "evaluation_ids": screen + remaining,
              "screen_size": len(screen), "labels": labels.tolist(),
              "dataset_manifest_sha256": sha256_file(dataset / "conversion_manifest.json"),
              "test_paths": [r["output"] for r in rows]}
    path = output / "split.json"
    if path.is_file():
        assert read(path) == result
    else:
        write_json(path, result)
    assert len(set(calibration) & set(result["evaluation_ids"])) == 0
    return result, manifest


def baselines(config, name, stage_config, manifest, normal, split, detector, test):
    info = config["models"][name]
    stage = resolve_path(info["benchmark"]) / read(resolve_path(info["binding"]))["stage"]
    with np.load(resolve_path(info["scores"])) as source:
        score_arrays = {key: source[key].copy() for key in source.files}
    source_inputs = read(resolve_path(stage_config["archives"][0]) / "inputs.json")
    samples = source_inputs["samples"]
    assert [row["path"] for row in samples] == split["test_paths"]
    cached = {}
    for budget in config["epsilon_pixels"]:
        cached[budget] = {}
        for attack in ("pgd", "autoattack"):
            token = f"{attack}_{budget}_255"
            group, reason = find_archived_group(
                stage_config, token, split["dataset_manifest_sha256"],
                read(resolve_path(info["binding"]))["checkpoint_sha256"], manifest["class_names"], samples,
            )
            if group is None:
                raise ValueError(reason)
            images = np.load(group[0], mmap_mode="r", allow_pickle=False)
            with np.load(stage / f"{token}_scores.npz") as source:
                pred = source["predictions"].copy()
            scores = score_arrays[f"{token}_Aspect-Subspace"]
            cached[budget][attack] = (images, pred, scores)
            # Match the archived full-dataset capture batches before attacking
            # arbitrary subsets, where CUDA kernels can use different reductions.
            current_pred, current_scores = evaluate(
                detector, torch.from_numpy(np.array(images)), torch.from_numpy(normal["bins"]),
                config["capture_batch_size"],
            )
            np.testing.assert_allclose(current_scores, scores, rtol=2e-5, atol=2e-6)
            np.testing.assert_array_equal(current_pred, pred)
    return cached


def accumulated(folder, count, batch_size, refinement=False):
    predictions, scores = [], []
    for start in range(0, count, batch_size):
        with np.load(folder / f"batch_{start:05d}.npz") as source:
            predictions.append(source["predictions"])
            scores.append(source["scores"])
    prediction, score = np.concatenate(predictions), np.concatenate(scores)
    assert len(prediction) == count
    if refinement:
        for path in sorted(folder.glob("refine_*.npz")):
            with np.load(path) as source:
                prediction[source["positions"]] = source["predictions"]
                score[source["positions"]] = source["scores"]
    return prediction, score


def images_at(folder, positions, batch_size):
    output = np.empty((len(positions), 1, 128, 128), dtype=np.float32)
    starts = positions // batch_size * batch_size
    for start in np.unique(starts):
        selected = starts == start
        with np.load(folder / f"batch_{start:05d}.npz") as source:
            output[selected] = source["images"][positions[selected] - start]
    return output


def run(config, pilot, resume_after_fix=False, replay=None):
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    output = resolve_path(config["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    cache = resolve_path(config["cache_root"])
    cache.mkdir(parents=True, exist_ok=True)
    source_hashes = {str(path.relative_to(ROOT)): sha256_file(path)
                     for path in sorted(Path(__file__).parent.glob("*.py"))}
    binding = {"config": config, "source_hashes": source_hashes, "pilot": pilot,
               "input_files": {info[key]: sha256_file(resolve_path(info[key]))
                               for info in config["models"].values() for key in ("binding", "scores")}}
    token = stable_hash(binding)[:8]
    state_file = output / (f"replay_{replay[0]}_{replay[1]}_{replay[2]}_{token}.json" if replay else
                           f"pilot_{token}.json" if pilot else "progress.json")
    state = read(state_file) if state_file.is_file() else {"binding": binding, "status": "running"}
    prior_state = None
    if state["binding"] != binding:
        previous = state["binding"]
        old_source = previous["source_hashes"]
        changed = {name for name in old_source.keys() | source_hashes.keys()
                   if old_source.get(name) != source_hashes.get(name)}
        permitted = {"research/r037_aspect_adaptive/core.py", "research/r037_aspect_adaptive/run.py"}
        equivalent = {key: value for key, value in previous.items() if key != "source_hashes"} == {
            key: value for key, value in binding.items() if key != "source_hashes"}
        if not (resume_after_fix and equivalent and {name.replace("\\", "/") for name in changed} <= permitted):
            raise ValueError("Configuration changed; for this code-only repair use --resume-after-fix")
        prior_state = copy.deepcopy(state)
        state.setdefault("source_history", []).append(old_source)
        state.update(binding=binding, status="running")
        state.pop("error", None)
    stats_output = output / ("replay" if replay else "pilot") if (pilot or replay) else output
    stats_output.mkdir(exist_ok=True)
    with FileLock(output / ("replay.lock" if replay else "pilot.lock" if pilot else "run.lock"), timeout=0):
        if prior_state is not None:
            if read(state_file)["binding"] != prior_state["binding"]:
                raise ValueError("Run state changed while acquiring the resume lock")
            old_token = stable_hash(prior_state["binding"])[:8]
            write_json(output / f"progress_before_fix_{old_token}.json", prior_state)
            for filename in ("metrics.csv", "实验记录.md"):
                source = output / filename
                if source.is_file():
                    source.with_name(f"{source.stem}_before_fix_{old_token}{source.suffix}").write_bytes(source.read_bytes())
        elif state_file.is_file() and read(state_file)["binding"] != binding:
            raise ValueError("Run state changed while acquiring the lock")
        state["status"] = "running"
        write_json(state_file, state)
        (output / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        split, manifest = split_data(config, output)
        ids_all = np.array(split["evaluation_ids"])
        cal_ids = np.array(split["calibration15_ids"])
        rows, timings = {}, []
        phases = [len(ids_all)] if replay else [0] if pilot else [split["screen_size"], len(ids_all)]
        if not pilot and not replay:
            phases.append("refine")
        try:
            for phase in phases:
                for name, info in config["models"].items():
                    if replay and name != replay[0]:
                        continue
                    model_folder = output / name
                    model_folder.mkdir(exist_ok=True)
                    print(f"PREPARE {name} phase={phase}", flush=True)
                    detector, test, labels, normal, stage_config, cal17_ids, development = prepare(config, name, model_folder)
                    np.testing.assert_array_equal(labels, split["labels"])
                    calibration15 = calibrate_threshold(normal["scores"][cal_ids], config["target_fpr"])
                    calibration17 = calibrate_threshold(normal["val_scores"][cal17_ids], config["target_fpr"])
                    scale = max(float(np.quantile(normal["scores"][cal_ids], .75) -
                                      np.quantile(normal["scores"][cal_ids], .25)), 1e-6)
                    write_json(model_folder / "thresholds.json", {"calibration15": calibration15,
                                                                 "calibration17": calibration17, "attack_scale": scale})
                    baseline_config = {**config, "epsilon_pixels": [replay[1]]} if replay else config
                    baseline = baselines(baseline_config, name, stage_config, manifest, normal, split, detector, test)
                    for budget in config["epsilon_pixels"]:
                        if replay and budget != replay[1]:
                            continue
                        attack_config = copy.deepcopy(config["attack"])
                        attack_config["epsilon"] = budget / 255
                        tau = calibration15["threshold"]
                        folder = cache / name / f"linf_{budget}_255"
                        folder.mkdir(parents=True, exist_ok=True)
                        if pilot:
                            val, val_labels, selection = development
                            correct = normal["val_predictions"][selection] == val_labels[selection].numpy()
                            selected = selection[correct][:8]
                            x, y = val[selected].to(config["device"]), val_labels[selected].to(config["device"])
                            bins = torch.from_numpy(normal["val_bins"][selected]).to(config["device"])
                            attack = build_attack(detector.encoder.model, {
                                "name": "pgd", "epsilon": budget / 255, "steps": 20,
                                "step_size": budget / 255 / 4, "random_start": True,
                            })
                            warm = attack(x, y).detach()
                            attack_config["profiles"] = [{"name": "pilot10", "steps": 10, "targets": 1,
                                                          "restarts": 1, "lambdas": [1.]}]
                            result = joint_attack(detector, x, y, bins, [warm], tau, scale,
                                                  attack_config, config["seed"])
                            save_pack(stats_output / f"{name}_{budget}.npz", result, selected)
                            timings.append({"model": name, "budget": budget, "seconds": result["seconds"],
                                            "gradient_images": result["gradient_images"]})
                            continue
                        count = len(ids_all) if phase == "refine" else phase
                        ids = ids_all[:count]
                        batch_size = info["batch_size"]
                        if phase == "refine":
                            prediction, score = accumulated(folder, count, batch_size)
                            eligible = normal["predictions"][ids] == labels[ids]
                            unresolved = eligible & ~((prediction != labels[ids]) & (score <= tau))
                            positions = np.flatnonzero(unresolved)[:attack_config["refinement"]["max_samples"]]
                            chunks = [(start, positions[start:start + batch_size]) for start in range(0, len(positions), batch_size)]
                            attack_config["profiles"] = [attack_config["refinement"]["profile"]]
                        else:
                            chunks = [(start, np.arange(start, min(start + batch_size, count)))
                                      for start in range(0, count, batch_size)]
                        for start, positions in chunks:
                            if replay and start != replay[2]:
                                continue
                            chosen = ids[positions]
                            filename = folder / (f"refine_{start:05d}.npz" if phase == "refine" else f"batch_{start:05d}.npz")
                            if replay:
                                filename = stats_output / f"{name}_{budget}_{start}.npz"
                            if not replay and verified(
                                filename, chosen, detector, torch.from_numpy(normal["bins"][chosen]), tau
                            ):
                                continue
                            warm = [torch.from_numpy(baseline[budget][kind][0][chosen].copy()).to(config["device"])
                                    for kind in ("pgd", "autoattack")]
                            if phase == "refine":
                                warm.insert(0, torch.from_numpy(images_at(folder, positions, batch_size)).to(config["device"]))
                            print(f"ATTACK {name} eps={budget} phase={phase} {start}/{count}", flush=True)
                            result = joint_attack(
                                detector, test[chosen].to(config["device"]),
                                torch.from_numpy(labels[chosen]).to(config["device"]),
                                torch.from_numpy(normal["bins"][chosen]).to(config["device"]),
                                warm, tau, scale, attack_config, config["seed"] + start + (999983 if phase == "refine" else 0),
                            )
                            save_pack(filename, result, chosen, positions if phase == "refine" else None)
                            if replay:
                                state.update(status="complete", model=name, budget=budget, batch_start=start)
                                write_json(state_file, state)
                                print(f"REPLAY PASSED {name} eps={budget} start={start}; {filename}", flush=True)
                                return
                        for method in ("pgd", "autoattack"):
                            _, predicted, scores = baseline[budget][method]
                            rows[name, budget, method] = metrics(name, budget, method, ids, labels, normal,
                                                                predicted[ids], scores[ids], calibration15, calibration17)
                        predicted, scores = accumulated(folder, count, batch_size, refinement=phase == "refine")
                        label = "adaptive+refine" if phase == "refine" else "adaptive"
                        rows[name, budget, label] = metrics(name, budget, label, ids, labels, normal,
                                                            predicted, scores, calibration15, calibration17)
                        write_report(output, list(rows.values()))
                        state.update(phase=phase, model=name, budget=budget, completed_samples=count)
                        write_json(state_file, state)
                        print(f"RESULT {name} eps={budget} {label} joint bypass "
                              f"{rows[name,budget,label]['joint_bypass_rate']:.4f}, n={count}", flush=True)
                    del detector, test
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if pilot:
                write_json(stats_output / "timings.json", timings)
            else:
                write_report(output, list(rows.values()), final=True)
            state.update(status="complete")
            write_json(state_file, state)
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            write_json(state_file, state)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/aspect_adaptive.yaml")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume-after-fix", action="store_true")
    parser.add_argument("--replay-batch", help="Replay one batch without changing formal outputs, e.g. resnet18:4:1008")
    args = parser.parse_args()
    config = load_config(args.config)
    replay = None
    if args.replay_batch:
        name, budget, start = args.replay_batch.split(":")
        replay = (name, int(budget), int(start))
        if (name not in config["models"] or replay[1] not in config["epsilon_pixels"]
                or replay[2] < 0 or replay[2] % config["models"][name]["batch_size"]
                or replay[2] >= 2425 - 10 * config["calibration_per_class"] or args.pilot):
            parser.error("Invalid replay model, budget, batch start, or pilot combination")
    run(config, args.pilot, args.resume_after_fix, replay)
