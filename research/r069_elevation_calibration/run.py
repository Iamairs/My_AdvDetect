"""Check small clean target-domain calibration on frozen MSTAR detector scores."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score, roc_curve

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import seed_everything, sha256_file
from research.r015_sar_benchmark.comparison import FeatureView, SharedReferenceScore, collect
from scripts.studies.mstar_render_comparison.run import read_json, write_csv, write_json
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


def draw_splits(scene, config):
    names = np.unique(scene)
    rng = np.random.default_rng(config["seed"])
    by_scene = {name: np.flatnonzero(scene == name) for name in names}
    for _ in range(config["repeats"]):
        pool = rng.permutation(names)[:config["pool_scenes"]]
        calibration = np.array([rng.choice(by_scene[name]) for name in pool])
        evaluation = ~np.isin(scene, pool)
        yield calibration, evaluation


def threshold(scores, fpr):
    return calibrate_threshold(scores, fpr)["threshold"]


def thresholds(source, target, original, config):
    source_center, source_upper = np.quantile(source, config["anchor_quantiles"])
    target_center, target_upper = np.quantile(target, config["anchor_quantiles"])
    if not (source_center > 0 and source_upper > source_center and target_upper > target_center):
        raise ValueError("Degenerate calibration quantiles")
    return {
        "source": original,
        "direct": threshold(target, config["target_fpr"]),
        "median_ratio": original * target_center / source_center,
        "quantile_transfer": target_center + (target_upper - target_center)
        * (original - source_center) / (source_upper - source_center),
    }


def restore_csrd_source_scores(run, dataset, inputs, val, selection, all_train):
    archived = read_json(run / "evaluation_config.json")
    recorded = Path(archived["checkpoint"])
    weights = run.parent / recorded.parent.name / recorded.name
    if sha256_file(weights) != inputs["checkpoint_sha256"]:
        raise ValueError("Classifier differs from score archive")
    payload = torch.load(weights, weights_only=True, map_location="cpu")
    validate_classifier_dataset(payload, dataset)
    seed_everything(archived["seed"])
    net = MstarClassifier(payload).cuda().eval().requires_grad_(False)
    view = FeatureView(net, archived["features"][archived["model"]]).eval()
    train_x, train_y = all_train
    batch = archived["batch_size"]
    _, train_features, _, _ = collect(view, train_x.cuda(), batch)
    detector = SharedReferenceScore(train_features, train_y, len(net.classes), archived["csrd"], archived["seed"])
    saved = torch.load(run / "detectors.pt", weights_only=True, map_location="cpu")["CSRD"]
    torch.testing.assert_close(detector.ids, saved["reference_ids"], rtol=0, atol=0)
    logits, stages, _, _ = collect(view, val[selection].cuda(), batch)
    scores = detector.score(stages, logits.argmax(1), batch).numpy()
    original = read_json(run / "thresholds.json")["CSRD"]["threshold"]
    np.testing.assert_allclose(threshold(scores, archived["target_fpr"]), original, rtol=0, atol=1e-7)
    return scores


def score_inputs(model, config, dataset, val, all_train):
    aspect = ROOT / config["aspect_archive"]
    binding = read_json(aspect / f"{model}_binding.json")
    if sha256_file(dataset / "conversion_manifest.json") != binding["dataset_sha256"]:
        raise ValueError("Dataset differs from aspect archive")
    run = ROOT / config["benchmark"] / config["stages"][model]
    split = read_json(run / "split.json")
    if split["calibration"] != binding["cal"]:
        raise ValueError("17 degree calibration samples are misaligned")
    val_ids = [row["id"] for row in split["calibration"]]
    csrd_source = restore_csrd_source_scores(run, dataset, binding, val, val_ids, all_train)
    with np.load(run / "clean_scores.npz", allow_pickle=False) as scores:
        labels, correct = scores["labels"], scores["labels"] == scores["predictions"]
        csrd_clean = scores["CSRD"]
    success, csrd_attacks = {}, {}
    for tag in config["conditions"]:
        with np.load(run / f"{tag}_scores.npz", allow_pickle=False) as scores:
            success[tag] = correct & (scores["predictions"] != labels)
            csrd_attacks[tag] = scores["CSRD"]
    with np.load(aspect / f"{model}_scores.npz", allow_pickle=False) as z:
        asp_source, asp_clean = z["cal_Aspect-Subspace"], z["normal_Aspect-Subspace"]
        asp_attacks = {tag: z[f"{tag}_Aspect-Subspace"] for tag in config["conditions"]}
    print(f"Verified score archives for {model}", flush=True)
    return labels, correct, success, {
        "CSRD": (csrd_source, csrd_clean, csrd_attacks),
        "Aspect-Subspace": (asp_source, asp_clean, asp_attacks),
    }


def evaluate(model, method, scores, correct, success, splits, config):
    source, clean, attacks = scores
    fpr_goal = config["target_fpr"]
    source_threshold = threshold(source, fpr_goal)
    history, fixed, ranking = [], [], []
    for condition, attack in attacks.items():
        negative, positive = clean[correct], attack[success[condition]]
        values = np.r_[negative, positive]
        truth = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
        fpr, tpr, _ = roc_curve(truth, values)
        ranking.append(dict(model=model, detector=method, condition=condition,
                            auroc=roc_auc_score(truth, values),
                            tpr_at_test_fpr_5=tpr[fpr <= fpr_goal].max()))
    for split, (ids, test) in enumerate(splits):
        for size in config["calibration_sizes"]:
            target = clean[ids[:size]]
            for approach, cutoff in thresholds(source, target, source_threshold, config).items():
                row = dict(model=model, detector=method, split=split, size=size, approach=approach, cutoff=cutoff,
                           n_test=int(test.sum()), fpr=float((clean[test] > cutoff).mean()))
                tpr = []
                for condition, attack in attacks.items():
                    positives = attack[test & success[condition]]
                    value = float((positives > cutoff).mean())
                    tpr.append(value)
                    fixed.append(dict(**row, condition=condition, n_success=len(positives), tpr=value))
                history.append(dict(**row, tpr=float(np.mean(tpr))))
    return history, fixed, ranking


def summarize(history):
    grouped = {}
    for row in history:
        key = (row["model"], row["detector"], row["size"], row["approach"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (model, detector, size, approach), rows in grouped.items():
        fpr = np.array([row["fpr"] for row in rows])
        tpr = np.array([row["tpr"] for row in rows])
        summary.append(dict(model=model, detector=detector, size=size, approach=approach,
                            mean_fpr=fpr.mean(), fpr_p10=np.quantile(fpr, .1), fpr_p90=np.quantile(fpr, .9),
                            mean_abs_fpr_error=np.abs(fpr - .05).mean(),
                            fraction_at_or_below_5=(fpr <= .05).mean(), mean_tpr=tpr.mean()))
    return summary


def main():
    config = yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text(encoding="utf-8"))
    dataset = ROOT / config["dataset"]
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cfg = {"dataset_root": str(dataset)}
    _, _, train, train_y, _ = read_data({**cfg, "split": "train"})
    _, _, val, _, _ = read_data({**cfg, "split": "val"})
    _, _, _, test_y, entries = read_data({**cfg, "split": "test"})
    manifest = read_json(dataset / "conversion_manifest.json")
    indexed = {row["output"]: row for row in manifest["records"]}
    scenes = np.array([indexed[row["path"]]["parent_scene"] for row in entries])
    if set(indexed[row["path"]]["depression_degrees"] for row in entries) != {"15"}:
        raise ValueError("Expected 15 degree evaluation chips")
    splits = list(draw_splits(scenes, config))
    for ids, mask in splits:
        assert len(np.unique(scenes[ids])) == len(ids)
        assert not set(scenes[ids]).intersection(scenes[mask])
    write_json(output / "splits.json", [dict(calibration_ids=ids.tolist(), evaluation_ids=np.flatnonzero(mask).tolist())
                                       for ids, mask in splits])
    history, fixed, ranking = [], [], []
    for model in config["stages"]:
        labels, correct, success, data = score_inputs(model, config, dataset, val, (train, train_y))
        np.testing.assert_array_equal(labels, test_y.numpy())
        for method, scores in data.items():
            rounds, conditions, roc = evaluate(model, method, scores, correct, success, splits, config)
            history.extend(rounds)
            fixed.extend(conditions)
            ranking.extend(roc)
    write_csv(output / "summary.csv", summarize(history))
    write_csv(output / "repeats.csv", history)
    write_csv(output / "per_attack.csv", fixed)
    write_csv(output / "ranking.csv", ranking)
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
