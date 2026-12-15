import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import yaml

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
CFG = yaml.safe_load((STUDY / "config.yaml").read_text(encoding="utf-8"))
OUT = ROOT / CFG["output_dir"]
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = json.loads((ROOT / CFG["frozen_score_manifest"]).read_text(encoding="utf-8"))
CLASSES = MANIFEST["class_order"]
CONDITIONS = [*CFG["standard_conditions"], *CFG["extended_conditions"]]
ROLES = ["normal", *CONDITIONS]


def write(file, rows):
    with (OUT / file).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def circle(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def pca_coordinates(source, train_ids, roles=ROLES):
    encoded = {r: [] for r in ["train", *roles]}
    for l in range(3):
        t = source[f"train_{l}"][train_ids].astype(float)
        mu = t.mean(0)
        _, _, vh = np.linalg.svd(t - mu, full_matrices=False)
        basis = vh[:32].T
        std = np.maximum(((t - mu) @ basis).std(0), 1e-5)
        for r in encoded:
            x = source[f"{r}_{l}"]
            if r == "train":
                x = x[train_ids]
            encoded[r].append(((x - mu) @ basis) / std)
    return {r: np.concatenate(v, axis=1) for r, v in encoded.items()}


class Reference:
    def __init__(self, feature, label, angle):
        self.bin = CFG["angle_grid"]
        self.count = CFG["reference_count"]
        self.rank = CFG["pca_rank"]
        self.x = {}
        self.a = {}
        self.shuffled = {}
        self.random = {}
        self.gmm = {}
        rng = np.random.default_rng(CFG["seed"])
        for c in range(len(CLASSES)):
            keep = label == c
            self.x[c] = feature[keep]
            self.a[c] = angle[keep]
            assert len(self.x[c]) >= self.count
            self.shuffled[c] = rng.permutation(self.a[c])
            self.random[c] = rng.choice(len(self.a[c]), self.count, replace=False)
            self.gmm[c] = GaussianMixture(
                n_components=2,
                covariance_type="diag",
                reg_covar=1e-4,
                random_state=CFG["seed"],
            ).fit(self.x[c])
        self.random_basis = np.linalg.qr(
            rng.normal(size=(feature.shape[1], self.rank))
        )[0]

    @lru_cache(maxsize=None)
    def neighborhood(self, c, bin_id, mode):
        target = bin_id * self.bin
        if mode == "random":
            ix = self.random[c]
        else:
            available = self.a[c] if mode == "angle" else self.shuffled[c]
            ix = np.argsort(circle(target, available), kind="stable")[: self.count]
        data = self.x[c][ix]
        mean = data.mean(0)
        _, sing, vt = np.linalg.svd(data - mean, full_matrices=False)
        return (
            mean,
            vt[: self.rank].T,
            sing[: self.rank] / np.sqrt(len(data) - 1),
            self.a[c][ix],
        )

    def projection(self, values, cls, angles, mode):
        result = np.empty((len(values), 5))
        bins = (np.rint(angles / self.bin).astype(int)) % (360 // self.bin)
        allmode = np.zeros_like(bins) if mode == "random" else bins
        for c, b in np.unique(np.stack([cls, allmode], axis=1), axis=0):
            mask = (cls == c) & (allmode == b)
            mean, basis, sigma, ref_angles = self.neighborhood(int(c), int(b), mode)
            residual = values[mask] - mean
            total = np.sum(residual**2, axis=1)
            direction = residual @ basis
            normal = np.maximum(total - np.sum(direction**2, axis=1), 0.0)
            excess = np.maximum(np.abs(direction) - CFG["parallel_sigma"] * sigma, 0)
            random = np.maximum(
                total - np.sum((residual @ self.random_basis) ** 2, axis=1), 0.0
            )
            span = circle(angles[mask, None], ref_angles).max(1)
            result[mask] = np.stack(
                (total, normal, normal + np.sum(excess**2, axis=1), random, span),
                axis=1,
            )
        result[:, :4] /= values.shape[1]
        return result

    def retrieve(self, values, classes):
        results = np.empty((len(values), 3))
        for c in np.unique(classes):
            ix = classes == c
            distance = cdist(values[ix], self.x[c], metric="sqeuclidean")
            near = np.argsort(distance, axis=1, kind="stable")[
                :, : CFG["retrieval_count"]
            ]
            phi = np.deg2rad(self.a[c][near])
            sine, cosine = np.mean(np.sin(phi), axis=1), np.mean(np.cos(phi), axis=1)
            estimate = np.rad2deg(np.arctan2(sine, cosine)) % 360
            estimate = np.where(
                np.hypot(sine, cosine) > 0.1, estimate, self.a[c][near[:, 0]]
            )
            knn = np.take_along_axis(distance, near, axis=1).mean(1) / values.shape[1]
            results[ix] = np.stack(
                (
                    estimate,
                    knn,
                    -self.gmm[c].score_samples(values[ix]) / values.shape[1],
                ),
                axis=1,
            )
        return results


def foreseen_predictions(data, role, top1, index):
    logits = data[f"{role}_logits"][index].copy()
    logits[np.arange(len(logits)), top1] = -np.inf
    return logits.argmax(1)


def score_role(ref, x, y, p, p2, a):
    score = {}
    for stage, c, t, mode in [
        ("oracle_random", y, a, "random"),
        ("oracle_shuffled", y, a, "shuffled"),
        ("oracle", y, a, "angle"),
        ("photo_random", p, a, "random"),
        ("photo_shuffled", p, a, "shuffled"),
        ("photo", p, a, "angle"),
    ]:
        result = ref.projection(x, c, t, mode)
        for k, v in [("distance", 0), ("perp", 1), ("bounded", 2)]:
            score[f"{stage}_{k}"] = result[:, v]
        if stage == "photo":
            score["photo_random_projection"] = result[:, 3]
            score["photo_max_reference_gap"] = result[:, 4]
    predicted = ref.retrieve(x, p)
    estimate = predicted[:, 0]
    estimated = ref.projection(x, p, estimate, "angle")
    score.update(
        estimated_distance=estimated[:, 0],
        estimated_perp=estimated[:, 1],
        estimated_bounded=estimated[:, 2],
        feature_knn=predicted[:, 1],
        global_gmm=predicted[:, 2],
        estimated_abs_error=circle(a, estimate),
    )
    other = ref.projection(x, p2, a, "angle")
    score["photo_top2_bounded"] = np.minimum(score["photo_bounded"], other[:, 2])
    other_est = ref.retrieve(x, p2)[:, 0]
    other_free = ref.projection(x, p2, other_est, "angle")
    score["estimated_top2_bounded"] = np.minimum(
        score["estimated_bounded"], other_free[:, 2]
    )
    return score


def auc(neg, pos):
    if not len(neg) or not len(pos):
        return None
    v = np.sort(neg)
    return float(
        np.mean(
            (
                np.searchsorted(v, pos, side="left")
                + np.searchsorted(v, pos, side="right")
            )
            / (2 * len(v))
        )
    )


def operating(neg, pos, cal):
    fpr = CFG["target_fpr"]
    if not len(neg) or not len(pos):
        return dict(
            n_clean=len(neg),
            n_success=len(pos),
            auc=None,
            observed_fpr=None,
            tpr=None,
            frozen_fpr=None,
            frozen_tpr=None,
        )
    matched = np.sort(neg)[len(neg) - int(fpr * len(neg)) - 1]
    rank = int(np.ceil((len(cal) + 1) * (1 - fpr)))
    fixed = np.sort(cal)[rank - 1] if len(cal) >= rank > 0 else np.inf
    return dict(
        n_clean=len(neg),
        n_success=len(pos),
        auc=auc(neg, pos),
        observed_fpr=float(np.mean(neg > matched)),
        tpr=float(np.mean(pos > matched)),
        frozen_fpr=float(np.mean(neg > fixed)),
        frozen_tpr=float(np.mean(pos > fixed)),
    )


def legacy_scores(key):
    path = ROOT / MANIFEST["models"][CFG["models"][key]]["file"]
    ref = next((ROOT / CFG["archive_baselines"]).glob(f"{key}_scores.npz"))
    with np.load(path, allow_pickle=False) as a, np.load(ref, allow_pickle=False) as b:
        out = {
            role: dict(
                csrd=a["clean" if role == "normal" else f"{role}_score"],
                md=b["MD_clean" if role == "normal" else f"MD_{role}"],
                lid=b["LID_clean" if role == "normal" else f"LID_{role}"],
            )
            for role in ROLES
        }
        for role in CONDITIONS:
            np.testing.assert_array_equal(a[f"{role}_success"], b[f"{role}_success"])
    return out


def original_pair_stats(model, source, z, angles, scenes):
    y = source["test_y"]
    mutual = circle(angles[:, None], angles)
    near = (
        (mutual >= 2) & (mutual <= 10) & (y[:, None] == y) & (scenes[:, None] != scenes)
    )
    far = (
        (mutual >= 65)
        & (mutual <= 85)
        & (y[:, None] == y)
        & (scenes[:, None] != scenes)
    )
    bases = np.flatnonzero(
        near.any(1) & far.any(1) & (source["normal_prediction"] == y)
    )
    a = np.where(near[bases], np.abs(mutual[bases] - 5), np.inf).argmin(1)
    b = np.where(far[bases], np.abs(mutual[bases] - 75), np.inf).argmin(1)
    clean = z["normal"]
    center = clean[bases]
    dist_near = np.linalg.norm(center - clean[a], axis=1) / np.sqrt(clean.shape[1])
    dist_far = np.linalg.norm(center - clean[b], axis=1) / np.sqrt(clean.shape[1])
    rows = []
    for role in CONDITIONS:
        keep = source[f"{role}_success"][bases]
        v = np.linalg.norm(z[role][bases] - center, axis=1)[keep] / np.sqrt(
            clean.shape[1]
        )
        rows.append(
            dict(
                model=model,
                condition=role,
                n_anchor=int(keep.sum()),
                near_angle_median=float(np.median(mutual[bases, a][keep])),
                far_angle_median=float(np.median(mutual[bases, b][keep])),
                natural_near=float(np.median(dist_near[keep])),
                natural_far=float(np.median(dist_far[keep])),
                attack_distance=float(np.median(v)),
                far_larger_than_attack=float(np.mean(dist_far[keep] > v)),
                near_larger_than_attack=float(np.mean(dist_near[keep] > v)),
            )
        )
    return rows


def score_all(model, source, train_ids, meta, roles, successful_only=True):
    z = pca_coordinates(source, train_ids)
    train_angles = np.array([x["angle"] for x in meta["train"]])
    test_angles = np.array([x["angle"] for x in meta["test"]])
    train_y = source["train_y"]
    y = source["test_y"]
    ref = Reference(z["train"], train_y[train_ids], train_angles[train_ids])
    values, details = {}, []
    normal = np.arange(len(y))
    idxs = {
        "normal": normal,
        **{
            r: (np.flatnonzero(source[f"{r}_success"]) if successful_only else normal)
            for r in roles
            if r != "normal"
        },
    }
    for r in roles:
        idx = idxs[r]
        p = source[f"{r}_prediction"][idx]
        p2 = foreseen_predictions(source, r, p, idx)
        result = score_role(ref, z[r][idx], y[idx], p, p2, test_angles[idx])
        known_gap = result.pop("photo_max_reference_gap")
        est = result.pop("estimated_abs_error")
        details.append(
            dict(
                model=model,
                role=r,
                median_farthest_reference_angle=float(np.median(known_gap)),
                p95_farthest_reference_angle=float(np.quantile(known_gap, 0.95)),
                median_angle_estimation_error=float(np.median(est)),
                p90_angle_estimation_error=float(np.quantile(est, 0.90)),
                est_within_15_deg=float(np.mean(est <= 15)),
            )
        )
        values[r] = {key: (idx, s) for key, s in result.items()}
    ref.neighborhood.cache_clear()
    return values, details, z


def slice_score(record, ids, n):
    orig, values = record
    mask = np.zeros(n, dtype=bool)
    mask[ids] = True
    return values[mask[orig]]


def main():
    meta = json.loads((OUT / "角度元数据.json").read_text(encoding="utf-8"))
    y = np.array([r["label"] for r in meta["test"]])
    scene = np.array([r["scene"] for r in meta["test"]])
    a = np.array([r["angle"] for r in meta["test"]])
    ta = np.array([r["angle"] for r in meta["train"]])
    split = list(
        StratifiedGroupKFold(3, shuffle=True, random_state=CFG["seed"]).split(
            y, y, scene
        )
    )
    assert all(not np.intersect1d(scene[c], scene[t]).size for c, t in split)
    ground, pair_rows, sectors, held, coverage, angle_fpr = [], [], [], [], [], []
    with threadpool_limits(limits=2):
        for model in CFG["models"]:
            with np.load(OUT / f"{model}_features.npz", allow_pickle=False) as f:
                s = dict(f)
            storage, match, z = score_all(model, s, np.arange(len(ta)), meta, ROLES)
            coverage.extend(match)
            pair_rows.extend(original_pair_stats(model, s, z, a, scene))
            legacy = legacy_scores(model)
            for name in ROLES:
                index = (
                    np.arange(len(y))
                    if name == "normal"
                    else np.flatnonzero(s[f"{name}_success"])
                )
                storage[name].update(
                    {m: (index, sc[index]) for m, sc in legacy[name].items()}
                )
            for fold, (cal, test) in enumerate(split, 1):
                for method in storage["normal"]:
                    cn = slice_score(storage["normal"][method], cal, len(y))
                    nn = slice_score(storage["normal"][method], test, len(y))
                    for role in CONDITIONS:
                        score = slice_score(storage[role][method], test, len(y))
                        ground.append(
                            dict(
                                model=model,
                                fold=fold,
                                method=method,
                                condition=role,
                                **operating(nn, score, cn),
                            )
                        )
                    rank = int(np.ceil((len(cn) + 1) * (1 - CFG["target_fpr"])))
                    tau = np.sort(cn)[rank - 1]
                    for lo in range(0, 360, 45):
                        inside = (a[test] >= lo) & (a[test] < lo + 45)
                        angle_fpr.append(
                            dict(
                                model=model,
                                fold=fold,
                                method=method,
                                lo=lo,
                                hi=lo + 45,
                                n_clean=int(inside.sum()),
                                false_alarms=int(np.sum((nn > tau) & inside)),
                            )
                        )
            # All clean and attacked images retain their original IDs.
            np.savez_compressed(
                OUT / f"{model}_aspect_scores.npz",
                **{
                    f"{r}_{m}": item[1]
                    for r, tab in storage.items()
                    for m, item in tab.items()
                },
                **{
                    f"{r}_ids": next(iter(tab.values()))[0]
                    for r, tab in storage.items()
                },
            )
            for lo, hi in CFG["held_out_sectors"]:
                # Apply an angular guard on both ends, including the 360-degree seam.
                midpoint = (lo + hi) / 2
                refids = np.flatnonzero(circle(ta, midpoint) > ((hi - lo) / 2 + 5))
                ev = np.flatnonzero((a >= lo) & (a < hi))
                cal = np.flatnonzero(
                    ~np.isin(scene, scene[ev]) & ((a < lo) | (a >= hi))
                )
                assert len(cal) > 300 and not np.intersect1d(scene[cal], scene[ev]).size
                result, _, _ = score_all(model, s, refids, meta, ROLES)
                sectors.append(
                    dict(
                        model=model,
                        sector_start=lo,
                        sector_end=hi,
                        n_ref=len(refids),
                        n_cal=len(cal),
                        n_test=len(ev),
                    )
                )
                for method in result["normal"]:
                    cn = slice_score(result["normal"][method], cal, len(y))
                    nn = slice_score(result["normal"][method], ev, len(y))
                    for r in CONDITIONS:
                        pos = slice_score(result[r][method], ev, len(y))
                        held.append(
                            dict(
                                model=model,
                                sector_start=lo,
                                sector_end=hi,
                                method=method,
                                condition=r,
                                **operating(nn, pos, cn),
                            )
                        )
                print(model, "sector", lo, hi, "done", flush=True)
            print(model, "full all conditions", flush=True)
    write("全角参考逐折指标.csv", ground)
    write("留出角度逐扇区指标.csv", held)
    write("分方位段冻结阈值误报.csv", angle_fpr)
    write("分数方向机制配对.csv", pair_rows)
    write("参考角误差与覆盖.csv", coverage)
    write("未见方位各扇区配置.csv", sectors)
    # Re-check that class-neutral AUC ranks agree with the library on a numerical tie.
    np.testing.assert_allclose(
        auc(np.array([1.0, 2.0]), np.array([2.0, 3.0])),
        roc_auc_score([0, 0, 1, 1], [1.0, 2.0, 2.0, 3.0]),
        rtol=0,
        atol=0,
    )
    print("completed", len(ground), len(held), len(angle_fpr), flush=True)


if __name__ == "__main__":
    main()
