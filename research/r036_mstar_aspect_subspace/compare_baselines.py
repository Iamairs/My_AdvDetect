"""Rank classifiers' detectors on the same cached samples and normal folds."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from evaluate_aspect import CFG, CONDITIONS, OUT, ROOT, operating


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rlt(model, labels):
    folder = ROOT / CFG["comparison_archives"]["rlt"]
    archived = read(folder / "locked_configuration.json")
    other = read(OUT / f"{model}_binding.json")["archived_scores"]
    audit = read(ROOT / other["audit"])
    expected = ROOT / CFG["feature_run"] / f"{model}_inputs.json"
    expected = read(expected)
    if (
        archived["checkpoint_sha256"] != expected["checkpoint_sha256"]
        or archived["split_sha256"] != expected["split_sha256"]
    ):
        raise ValueError("RLT weights or split binding differs")
    cache = ROOT / archived["evaluation_cache"] / model
    for role in CFG["standard_conditions"]:
        manifest = read(cache / role / "manifest.json")
        if manifest["adv_sha256"] != audit["conditions"][role]["image_sha256"]:
            raise ValueError(f"{role}: RLT cache differs")
    with np.load(folder / "scores.npz") as scores:
        np.testing.assert_array_equal(labels, scores["labels"])
        return {
            f"rlt_{role}": scores[f"RLT_{role}"]
            for role in ["clean", *CFG["standard_conditions"]]
        }


def frozen_counts(clean, attacked, indices, folds):
    false_pos = true_pos = 0
    for cal, test in folds:
        rank = int(np.ceil((len(cal) + 1) * (1 - CFG["target_fpr"])))
        threshold = np.sort(clean[cal])[rank - 1]
        false_pos += int(np.count_nonzero(clean[test] > threshold))
        true_pos += int(np.count_nonzero(attacked[np.isin(indices, test)] > threshold))
    return false_pos, true_pos


def summarize(model, method, condition, scores, clean, indices, folds):
    attacked = scores[indices]
    result = operating(clean, attacked, clean)
    all_results = operating(clean, scores, clean)
    fp, tp = frozen_counts(clean, attacked, indices, folds)
    return dict(
        model=model,
        method=method,
        condition=condition,
        n_clean=len(clean),
        n_success=len(indices),
        auc=result["auc"],
        tpr_at_5=result["tpr"],
        fpr_at_5=result["observed_fpr"],
        frozen_fp=fp,
        frozen_tp=tp,
        frozen_fpr=fp / len(clean),
        frozen_tpr=tp / len(indices),
        auc_all=all_results["auc"],
        tpr_at_5_all=all_results["tpr"],
    )


def main():
    meta = read(OUT / "角度元数据.json")
    labels = np.array([r["label"] for r in meta["test"]])
    scenes = [r["scene"] for r in meta["test"]]
    folds = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=CFG["seed"]).split(
            labels, labels, scenes
        )
    )
    rows = []
    for model in CFG["models"]:
        with (
            np.load(OUT / f"{model}_extended_paper_scores.npz") as paper,
            np.load(OUT / f"{model}_matched_baseline_scores.npz") as matched,
            np.load(OUT / f"{model}_aspect_scores.npz") as existing,
        ):
            rlt = load_rlt(model, labels) if model == "resnet18" else {}
            arrays = dict(paper) | dict(matched) | rlt
            for anchor in arrays:
                if anchor.endswith("_clean"):
                    key = anchor.removesuffix("_clean")
                elif anchor.endswith("_normal"):
                    key = anchor.removesuffix("_normal")
                else:
                    continue
                clean = arrays[anchor]
                for role in CONDITIONS:
                    item = f"{key}_{role}"
                    if item in arrays:
                        rows.append(
                            summarize(
                                model,
                                key,
                                role,
                                arrays[item],
                                clean,
                                existing[f"{role}_ids"],
                                folds,
                            )
                        )
    previous = pd.read_csv(OUT / "主实验逐模型逐攻击.csv")
    previous_all = pd.read_csv(OUT / "全部扰动输出逐模型逐攻击.csv")
    keys = ["model", "method", "condition"]
    previous = previous.merge(
        previous_all[keys + ["auc", "tpr_at_5"]].rename(
            columns={"auc": "auc_all", "tpr_at_5": "tpr_at_5_all"}
        ),
        on=keys,
        validate="one_to_one",
    )
    complete = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    assert not complete.duplicated(keys).any()
    measures = [
        "auc",
        "tpr_at_5",
        "frozen_fpr",
        "frozen_tpr",
        "auc_all",
        "tpr_at_5_all",
    ]
    average = complete.groupby(["model", "method"])[measures].mean().reset_index()
    counts = complete.groupby(["model", "method"]).condition.nunique()
    average["conditions"] = [
        counts[m, method] for m, method in zip(average.model, average.method)
    ]
    standard = complete[complete.condition.isin(CFG["standard_conditions"])]
    standard = standard.groupby(["model", "method"])[measures].mean().reset_index()
    for filename, table in [
        ("扩展对比逐攻击", complete),
        ("扩展对比全条件均值", average),
        ("扩展对比共同四条件均值", standard),
    ]:
        table.to_csv(OUT / f"{filename}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
