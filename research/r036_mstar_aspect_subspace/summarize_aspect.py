import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from evaluate_aspect import (
    CFG,
    CONDITIONS,
    OUT,
    ROOT,
    Reference,
    auc,
    circle,
    operating,
    pca_coordinates,
)

LEGACY_EXTRA = {"fs": "FS", "lr": "LR", "dofa": "DoFA"}


def direction_rows(model, source, meta):
    test_y = source["test_y"]
    train_y = source["train_y"]
    ta = np.array([r["angle"] for r in meta["train"]])
    a = np.array([r["angle"] for r in meta["test"]])
    scene = np.array([r["scene"] for r in meta["test"]])
    with threadpool_limits(limits=2):
        z = pca_coordinates(source, np.arange(len(ta)))
        ref = Reference(z["train"], train_y, ta)
    clean = z["normal"]
    distances = circle(a[:, None], a)
    permitted = (
        (distances >= 2)
        & (distances <= 10)
        & (test_y[:, None] == test_y)
        & (scene[:, None] != scene)
    )
    anchors = np.flatnonzero(permitted.any(1) & (source["normal_prediction"] == test_y))
    neighbors = np.where(
        permitted[anchors], np.abs(distances[anchors] - 5), np.inf
    ).argmin(1)
    angle_bins = np.rint(a[anchors] / CFG["angle_grid"]).astype(int) % (
        360 // CFG["angle_grid"]
    )
    bases = np.array(
        [
            ref.neighborhood(int(c), int(b), "angle")[1]
            for c, b in zip(test_y[anchors], angle_bins)
        ]
    )

    def perp_fraction(delta, basis):
        parallel = np.einsum("nd,ndr->nr", delta, basis)
        magnitude = (delta**2).sum(1)
        return 1 - (parallel**2).sum(1) / np.maximum(magnitude, 1e-12)

    natural = clean[neighbors] - clean[anchors]
    natural_ratio = perp_fraction(natural, bases)
    for condition in CONDITIONS:
        successful = source[f"{condition}_success"][anchors]
        delta = z[condition][anchors] - clean[anchors]
        adv_ratio = perp_fraction(delta, bases)
        yield dict(
            model=model,
            condition=condition,
            n=int(successful.sum()),
            natural_perp_median=np.median(natural_ratio[successful]),
            perturbed_perp_median=np.median(adv_ratio[successful]),
            fraction_adv_more_perp=np.mean(
                adv_ratio[successful] > natural_ratio[successful]
            ),
        )
    ref.neighborhood.cache_clear()


def main():
    meta = json.loads((OUT / "角度元数据.json").read_text(encoding="utf-8"))
    label = np.array([r["label"] for r in meta["test"]])
    scene = np.array([r["scene"] for r in meta["test"]])
    folds = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=CFG["seed"]).split(
            label, label, scene
        )
    )
    conditions, direction = [], []
    for model in CFG["models"]:
        with (
            np.load(OUT / f"{model}_features.npz") as source,
            np.load(OUT / f"{model}_aspect_scores.npz") as files,
        ):
            data = dict(files)
            direction.extend(direction_rows(model, source, meta))
        archive = ROOT / CFG["archive_baselines"] / f"{model}_scores.npz"
        with np.load(archive) as baselines:
            np.testing.assert_array_equal(baselines["labels"], label)
            np.testing.assert_array_equal(baselines["MD_clean"], data["normal_md"])
            for new, raw in LEGACY_EXTRA.items():
                data[f"normal_{new}"] = baselines[f"{raw}_clean"]
                for name in CONDITIONS:
                    idx = data[f"{name}_ids"]
                    np.testing.assert_array_equal(
                        idx, np.flatnonzero(baselines[f"{name}_success"])
                    )
                    data[f"{name}_{new}"] = baselines[f"{raw}_{name}"][idx]
        for col in sorted(
            k for k in data if k.startswith("normal_") and k != "normal_ids"
        ):
            method = col.removeprefix("normal_")
            for name in CONDITIONS:
                neg, pos, ids = data[col], data[f"{name}_{method}"], data[f"{name}_ids"]
                assert (
                    len(neg) == 2425
                    and len(pos)
                    and np.isfinite(neg).all()
                    and np.isfinite(pos).all()
                )
                frozen_fp, frozen_tp = 0, 0
                for cal, test in folds:
                    rank = int(np.ceil((len(cal) + 1) * (1 - CFG["target_fpr"])))
                    cutoff = np.sort(neg[cal])[rank - 1]
                    frozen_fp += np.count_nonzero(neg[test] > cutoff)
                    frozen_tp += np.count_nonzero(pos[np.isin(ids, test)] > cutoff)
                stats = operating(neg, pos, neg)
                conditions.append(
                    dict(
                        model=model,
                        method=method,
                        condition=name,
                        n_clean=len(neg),
                        n_success=len(pos),
                        auc=auc(neg, pos),
                        tpr_at_5=stats["tpr"],
                        fpr_at_5=stats["observed_fpr"],
                        frozen_fp=frozen_fp,
                        frozen_tp=frozen_tp,
                        frozen_fpr=frozen_fp / len(neg),
                        frozen_tpr=frozen_tp / len(pos),
                    )
                )
    table = pd.DataFrame(conditions)
    table.to_csv(OUT / "主实验逐模型逐攻击.csv", index=False, encoding="utf-8-sig")
    measures = ["auc", "tpr_at_5", "frozen_fpr", "frozen_tpr"]
    table.groupby(["model", "method"])[measures].mean().reset_index().to_csv(
        OUT / "主实验逐模型汇总.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(direction).to_csv(
        OUT / "同锚点投影方向检验.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
