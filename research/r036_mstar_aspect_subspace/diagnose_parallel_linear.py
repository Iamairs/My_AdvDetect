"""Trace the effect of the nonnegative parallel penalty on the archived decisions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_aspect import CFG, ROOT
from prepare_features import read, sha256_file


SETTINGS = CFG["parallel_diagnosis"]
DEST = ROOT / SETTINGS["output_dir"]
FPR = CFG["target_fpr"]


def threshold(scores):
    index = len(scores) - int(np.floor(len(scores) * FPR)) - 1
    return float(np.partition(scores, index)[index])


def conservative_threshold(scores):
    rank = int(np.ceil((len(scores) + 1) * (1 - FPR)))
    return float(np.partition(scores, rank - 1)[rank - 1])


def two_scores(archive, role):
    orthogonal = archive[f"{role}_Aspect-Orthogonal"]
    full = archive[f"{role}_Aspect-Subspace"]
    penalty = full - orthogonal
    assert np.all(np.isfinite(penalty)) and np.min(penalty) >= -1e-12
    return orthogonal, full, penalty


def auc(clean, disturbed):
    truth = np.r_[np.zeros(len(clean)), np.ones(len(disturbed))]
    return float(roc_auc_score(truth, np.r_[clean, disturbed]))


def bootstrap(scenes, clean, attacks, correct):
    groups = [np.flatnonzero(scenes == scene) for scene in np.unique(scenes)]
    rng = np.random.default_rng(SETTINGS["bootstrap_seed"])
    samples = []
    for _ in range(SETTINGS["bootstrap_repetitions"]):
        ids = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        normal_ids = ids[correct[ids]]
        old_cut, new_cut = [threshold(x[normal_ids]) for x in clean[:2]]
        differences = []
        for old, new, success in attacks:
            selected = ids[success[ids]]
            differences.append(
                np.mean(new[selected] > new_cut) - np.mean(old[selected] > old_cut)
            )
        samples.append(np.mean(differences))
    return np.quantile(samples, [0.025, 0.975]).tolist()


def analyze(model, baseline_root, archive_root, stage_name):
    stage = baseline_root / stage_name
    config = read(stage / "evaluation_config.json")
    binding = read(archive_root / f"{model}_binding.json")
    dataset = Path(config["dataset_root"])
    manifest_file = dataset / "conversion_manifest.json"
    dataset_hash = sha256_file(manifest_file)
    assert binding["dataset_sha256"] == dataset_hash
    assert binding["stage"] == stage_name
    assert binding["checkpoint_sha256"] == sha256_file(Path(config["checkpoint"]))
    archive_inputs = read(Path(config["archives"][0]) / "inputs.json")
    assert archive_inputs["conversion_manifest_sha256"] == dataset_hash
    assert archive_inputs["checkpoint_sha256"][model] == binding["checkpoint_sha256"]
    entries = archive_inputs["samples"]
    mapped = {row["output"]: row for row in read(manifest_file)["records"]}
    refs = [mapped[row["path"]] for row in entries]
    assert all(
        a["png_sha256"] == b["png_sha256"] for a, b in zip(entries, refs, strict=True)
    )
    scenes = np.array([row["parent_scene"] for row in refs])
    with np.load(stage / "clean_scores.npz") as f:
        labels = f["labels"]
        correct = f["predictions"] == labels
    np.testing.assert_array_equal(labels, [row["label"] for row in entries])
    records, cases, attacks, classes = [], [], [], []
    with np.load(archive_root / f"{model}_scores.npz") as f:
        normal = two_scores(f, "normal")
        calibration = two_scores(f, "cal")
        clean_orth, clean_full, clean_penalty = [x[correct] for x in normal]
        tau_orth, tau_full = threshold(clean_orth), threshold(clean_full)
        shift = tau_full - tau_orth
        normal_new_alarm = (clean_orth <= tau_orth) & (clean_full > tau_full)
        normal_old_alarm = (clean_orth > tau_orth) & (clean_full <= tau_full)
        fpr_fixed = [
            float(np.mean(x > conservative_threshold(y)))
            for x, y in zip(normal[:2], calibration[:2], strict=True)
        ]
        cal_labels = np.array([row["label"] for row in binding["cal"]])
        correct_labels = labels[correct]
        for label, name in enumerate(archive_inputs["class_names"]):
            test_class = correct_labels == label
            cal_class = cal_labels == label
            suppress_class_penalty = np.where(test_class, clean_orth, clean_full)
            classes.append(
                dict(
                    model=model,
                    class_name=name,
                    n_test=int(test_class.sum()),
                    n_cal=int(cal_class.sum()),
                    penalty_test_rate=np.mean(clean_penalty[test_class] > 1e-12),
                    penalty_cal_rate=np.mean(calibration[2][cal_class] > 1e-12),
                    new_false_alarm=int((normal_new_alarm & test_class).sum()),
                    old_false_alarm=int((normal_old_alarm & test_class).sum()),
                    tau_without_class_penalty=threshold(suppress_class_penalty),
                    tau_full=tau_full,
                )
            )
        for idx in np.flatnonzero(normal_new_alarm | normal_old_alarm):
            sample = entries[np.flatnonzero(correct)[idx]]
            cases.append(
                dict(
                    model=model,
                    condition="normal",
                    sample=sample["path"],
                    outcome="gained" if normal_new_alarm[idx] else "lost",
                    residual=clean_orth[idx],
                    penalty=clean_penalty[idx],
                    full=clean_full[idx],
                    tau_orth=tau_orth,
                    tau_full=tau_full,
                )
            )
        for role in config["conditions"]:
            with np.load(stage / f"{role}_scores.npz") as history:
                success = correct & (history["predictions"] != labels)
            attack = two_scores(f, role)
            attacks.append((*attack[:2], success))
            old, new, p = [x[success] for x in attack]
            original_p = normal[2][success]
            old_hit, new_hit = old > tau_orth, new > tau_full
            middle_hit = old > tau_full
            lost, gained = old_hit & ~new_hit, new_hit & ~old_hit
            assert np.all(p[lost] < shift + 1e-12)
            assert np.all(p[gained] > shift - 1e-12)
            a00, a01 = auc(clean_orth, old), auc(clean_orth, new)
            a10, a11 = auc(clean_full, old), auc(clean_full, new)
            records.append(
                dict(
                    model=model,
                    condition=role,
                    n_attack=int(success.sum()),
                    n_clean=int(correct.sum()),
                    n_normal_new_alarm=int(normal_new_alarm.sum()),
                    n_normal_old_alarm=int(normal_old_alarm.sum()),
                    tau_orth=tau_orth,
                    tau_full=tau_full,
                    tau_shift=shift,
                    fixed_fpr_orth=fpr_fixed[0],
                    fixed_fpr_full=fpr_fixed[1],
                    clean_penalty_rate=np.mean(clean_penalty > 1e-12),
                    cal_penalty_rate=np.mean(calibration[2] > 1e-12),
                    attack_penalty_rate=np.mean(p > 1e-12),
                    penalized_attack=int((p > 1e-12).sum()),
                    penalized_attack_already_detected=int(
                        ((p > 1e-12) & old_hit).sum()
                    ),
                    clean_penalty_p95=np.quantile(clean_penalty, 0.95),
                    attack_penalty_p95=np.quantile(p, 0.95),
                    attack_penalty_greater_than_original=np.mean(
                        p > original_p + 1e-12
                    ),
                    lost=int(lost.sum()),
                    gained=int(gained.sum()),
                    lost_without_penalty=int(np.sum(p[lost] <= 1e-12)),
                    lost_penalty_median=np.median(p[lost]) if lost.any() else None,
                    old_hits=int(old_hit.sum()),
                    after_raising_threshold=int(middle_hit.sum()),
                    new_hits=int(new_hit.sum()),
                    auc_orth=a00,
                    auc_full=a11,
                    auc_effect_on_normal=((a10 - a00) + (a11 - a01)) / 2,
                    auc_effect_on_attack=((a01 - a00) + (a11 - a10)) / 2,
                )
            )
            changed = lost | gained
            for idx in np.flatnonzero(changed):
                sample = entries[np.flatnonzero(success)[idx]]
                cases.append(
                    dict(
                        model=model,
                        condition=role,
                        sample=sample["path"],
                        outcome="lost" if lost[idx] else "gained",
                        residual=float(old[idx]),
                        penalty=float(p[idx]),
                        full=float(new[idx]),
                        tau_orth=tau_orth,
                        tau_full=tau_full,
                    )
                )
        interval = bootstrap(scenes, normal, attacks, correct)
    return (
        records,
        cases,
        classes,
        dict(
            model=model,
            n_scene=len(set(scenes)),
            ci_low=interval[0],
            ci_high=interval[1],
        ),
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows, cases, intervals, class_rows = [], [], [], []
    ablation = CFG["linear_ablation"]
    for settings, portfolio in [
        (ablation, CFG["linear_replay"]),
        (ablation["backbone_extension"], ablation["backbone_extension"]),
    ]:
        benchmark = ROOT / portfolio["benchmark"]
        scores = ROOT / settings["output_dir"]
        for model, setup in portfolio["runs"].items():
            data, changed, classes, uncertainty = analyze(
                model, benchmark, scores, setup["stage"]
            )
            rows.extend(data)
            cases.extend(changed)
            class_rows.extend(classes)
            intervals.append(uncertainty)
            print(model, uncertainty, flush=True)
    for filename, data in [
        ("逐条件诊断", rows),
        ("报警翻转样本", cases),
        ("场景配对区间", intervals),
        ("正常图按类别诊断", class_rows),
    ]:
        pd.DataFrame(data).to_csv(
            DEST / f"{filename}.csv", index=False, encoding="utf-8-sig"
        )


if __name__ == "__main__":
    main()
