"""Evaluate the allowed parallel movement with the established MSTAR split."""

import json
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_aspect import CFG, CONDITIONS, OUT, ROOT, operating
from sweep_aspect import COUNTS, SETTINGS, score_model


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores_for(model, part, data, results, ranks, multiples, splits):
    ids = splits[part]
    calibration = splits["cal"]
    scores = results["normal"][0]
    for ki, ri, mi in product(
        range(len(COUNTS)), range(len(ranks)), range(len(multiples))
    ):
        normal = scores[:, ki, ri, mi]
        for condition in CONDITIONS:
            accept = ids[data[f"{condition}_success"][ids]]
            positive = results[condition][0][accept, ki, ri, mi]
            metric = operating(normal[ids], positive, normal[calibration])
            yield dict(
                model=model,
                split=part,
                k=COUNTS[ki],
                rank=ranks[ri],
                gamma=str(multiples[mi]),
                condition=condition,
                **metric,
            )


def select(table, multiples):
    order = table.groupby(["k", "rank", "gamma"], as_index=False)[["auc", "tpr"]].mean()
    order["order_gamma"] = order.gamma.map({str(x): i for i, x in enumerate(multiples)})
    best = order.sort_values(
        ["tpr", "auc", "k", "rank", "order_gamma"],
        ascending=[False, False, True, True, True],
    ).iloc[0]
    return dict(k=int(best.k), rank=int(best["rank"]), gamma=best.gamma)


def main():
    extended = ROOT / SETTINGS["rank_extension"]["output_dir"]
    configuration = SETTINGS["parallel_extension"]
    dest = ROOT / configuration["output_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    ranks = [r for r in SETTINGS["rank_extension"]["ranks"] if r > 0]
    multiples = [float(g) for g in configuration["sigmas"]]
    splits = {k: np.array(v) for k, v in load(extended / "split.json").items()}
    (dest / "split.json").write_bytes((extended / "split.json").read_bytes())
    locked = load(extended / "开发集锁定配置.json")
    meta = load(OUT / "角度元数据.json")
    train_a = np.array([row["angle"] for row in meta["train"]])
    test_a = np.array([row["angle"] for row in meta["test"]])
    rows, choices = [], {}
    with threadpool_limits(limits=2):
        for model in CFG["models"]:
            with np.load(OUT / f"{model}_features.npz") as f:
                source = dict(f)
            result = score_model(
                source, train_a, test_a, ranks=ranks, parallel_sigmas=multiples
            )
            dev = pd.DataFrame(
                scores_for(model, "dev", source, result, ranks, multiples, splits)
            )
            k, rank = locked[model]["all"].values()
            held = dev[(dev.k == k) & (dev["rank"] == rank)]
            choices[model] = {
                "fixed_k_rank": select(held, multiples),
                "joint": select(dev, multiples),
            }
            (dest / "开发集锁定配置.json").write_text(
                json.dumps(choices, indent=2), encoding="utf-8"
            )
            rows.extend(dev.to_dict("records"))
            rows.extend(
                scores_for(model, "test", source, result, ranks, multiples, splits)
            )
            print(model, choices[model], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(dest / "逐攻击指标.csv", index=False, encoding="utf-8-sig")
    frame.groupby(["model", "split", "k", "rank", "gamma"], as_index=False)[
        ["auc", "tpr", "observed_fpr", "frozen_fpr", "frozen_tpr"]
    ].mean().to_csv(dest / "配置均值.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
