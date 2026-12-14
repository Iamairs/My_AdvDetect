import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_aspect import CFG, CONDITIONS, OUT, auc, circle, pca_coordinates


def center_table(z, y, a, seed, mode):
    rng = np.random.default_rng(seed)
    centers = []
    ticks = np.arange(0, 360, CFG["angle_grid"])
    for c in range(int(y.max()) + 1):
        features, angles = z[y == c], a[y == c]
        count = CFG["reference_count"]
        if mode == "fixed_random":
            ids = rng.choice(len(angles), count, replace=False)
            centers.append(
                np.broadcast_to(features[ids].mean(0), (len(ticks), z.shape[1]))
            )
        else:
            shuffled = rng.permutation(angles)
            ids = np.argsort(circle(ticks[:, None], shuffled), axis=1, kind="stable")[
                :, :count
            ]
            centers.append(features[ids].mean(1))
    return np.array(centers)


def main():
    meta = json.loads((OUT / "角度元数据.json").read_text(encoding="utf-8"))
    train_angle = np.array([r["angle"] for r in meta["train"]])
    test_angle = np.array([r["angle"] for r in meta["test"]])
    count = 360 // CFG["angle_grid"]
    bins = np.rint(test_angle / CFG["angle_grid"]).astype(int) % count
    rows = []
    with threadpool_limits(limits=2):
        for model in CFG["models"]:
            with (
                np.load(OUT / f"{model}_features.npz") as f,
                np.load(OUT / f"{model}_aspect_scores.npz") as main,
            ):
                z = pca_coordinates(f, np.arange(len(train_angle)))
                y = f["train_y"]
                role_ids = {r: main[f"{r}_ids"] for r in ["normal", *CONDITIONS]}
                roles = {
                    r: (z[r][ix], f[f"{r}_prediction"][ix], bins[ix])
                    for r, ix in role_ids.items()
                }
                observed = {r: main[f"{r}_photo_distance"] for r in roles}
                for mode in ["fixed_random", "shuffled_aspect"]:
                    for trial in range(20):
                        seed = CFG["seed"] + trial
                        centers = center_table(z["train"], y, train_angle, seed, mode)
                        score = {
                            r: ((emb - centers[cls, bn]) ** 2).mean(1)
                            for r, (emb, cls, bn) in roles.items()
                        }
                        for r in CONDITIONS:
                            neg, pos = score["normal"], score[r]
                            tau = np.sort(neg)[
                                len(neg) - int(CFG["target_fpr"] * len(neg)) - 1
                            ]
                            true_neg, true_pos = observed["normal"], observed[r]
                            local_tau = np.sort(true_neg)[
                                len(neg) - int(CFG["target_fpr"] * len(neg)) - 1
                            ]
                            rows.append(
                                dict(
                                    model=model,
                                    condition=r,
                                    reference=mode,
                                    seed=seed,
                                    random_auc=auc(neg, pos),
                                    local_auc=auc(true_neg, true_pos),
                                    random_tpr=np.mean(pos > tau),
                                    local_tpr=np.mean(true_pos > local_tau),
                                )
                            )
    pd.DataFrame(rows).to_csv(
        OUT / "随机选参20次复验.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
