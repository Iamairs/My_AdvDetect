"""Evaluate the frozen five-view detector, matching the success set across methods."""

import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from extract import HERE, DEST, BENCH, C, read_json, require, sha256_file
from position import grouped, P, DST
from advdetect.evaluation.metrics import calibrate_threshold


def load(model, role, offset=0):
    file = DEST / model / f"{role}_{offset}.npz"
    item = read_json(file.with_suffix(".json"))
    b = item["binding"]
    require(
        item["digest"] == sha256_file(file)
        and b["code"] == sha256_file(HERE / "extract.py")
        and b["config"] == sha256_file(HERE / "config.yaml")
        and b["role"] == role
        and b["offset"] == offset
        and b["model"] == model
        and b["projection"] == sha256_file(file.parent / "projection.npy"),
        file,
    )
    with np.load(file) as z:
        return dict(z)


def energy(d):
    return np.column_stack((d["deep"], d["decision"]))


def scores(d, scale):
    h, z = (energy(d) / scale).T
    peak = np.maximum(h, z)
    return dict(five=peak / (1 + peak) + d["conflict"], no_vote=peak, deep=h, logit=z)


def pct(v):
    return float(100 * np.mean(v)) if len(v) else np.nan


def measure(n, a, cut, mask):
    v = a[mask]
    require(np.isfinite(n).all() and np.isfinite(a).all() and len(v) > 0, "score")
    y = np.r_[np.zeros(len(n)), np.ones(len(v))]
    limit = np.sort(n)[len(n) - int(np.floor(len(n) * C["target_fpr"])) - 1]
    return dict(
        n=len(n),
        fp=int((n > cut).sum()),
        fpr=pct(n > cut),
        pos=len(v),
        tp=int((v > cut).sum()),
        tpr=pct(v > cut),
        auc=roc_auc_score(y, np.r_[n, v]),
        tpr5=pct(v > limit),
        tpr_all=pct(a > cut),
        threshold=cut,
    )


def archived(name, tag, d):
    with np.load(BENCH / name / f"{tag}_scores.npz") as file:
        np.testing.assert_array_equal(file["indices"], np.arange(len(d["y"])))
        np.testing.assert_array_equal(file["labels"], d["y"])
        np.testing.assert_array_equal(file["prediction"], d["archive"])
        return dict(file)


def evaluate(name, marks):
    scale = np.quantile(energy(load(name, "selection")), C["scale_quantile"], axis=0)
    require(min(scale) > 0, name)
    calibration = scores(load(name, "calibration"), scale)
    cut = {k: calibrate_threshold(v, C["target_fpr"])["threshold"] for k, v in calibration.items()}
    old = read_json(BENCH / name / "thresholds.json")
    normal = {i: load(name, "clean", i) for i in C["right_pixels"]}
    n = normal[0]
    clean = scores(n, scale)
    prior = archived(name, "clean", n)
    y = n["y"]
    correct = (n["pred"] == y) & (n["archive"] == y)
    require(np.array_equal(n["pred"], n["archive"]), "clean predictions")
    cn = clean["five"] > cut["five"]
    p = grouped(y) if (DST / "positions.txt").is_file() else np.full(len(y), "-")
    rows, shift, position, common = [], [], [], []
    for role in C["attacks"]:
        attack = load(name, role)
        a = scores(attack, scale)
        historical = archived(name, role, attack)
        ok = correct & (attack["archive"] != y) & (attack["pred"] != y)
        det = a["five"] > cut["five"]
        base = dict(
            model=name,
            attack=role,
            clean_accuracy=pct(correct),
            archive_pos=int((correct & (attack["archive"] != y)).sum()),
            pred_changes=int((attack["pred"] != attack["archive"]).sum()),
        )
        for k in [*clean, *old]:
            if k in clean:
                neg, pos, tau = clean[k], a[k], cut[k]
            else:
                neg, pos, tau = prior[k], historical[k], old[k]["threshold"]
                require(old[k]["target_fpr"] == C["target_fpr"], k)
            rows.append(
                dict(
                    **base,
                    method=k,
                    **measure(neg, pos, tau, ok),
                    wrong_fpr=pct(neg[~correct] > tau),
                )
            )
        shared = ok.copy()
        shared_wrong = ok.copy()
        decisions = {0: det}
        for i in C["right_pixels"][1:]:
            b = load(name, role, i)
            nc = normal[i]
            joint = ok & (nc["pred"] == y) & (b["pred"] != y)
            same = joint & (b["pred"] == attack["pred"])
            before = det[joint]
            after = scores(b, scale)["five"] > cut["five"]
            shared &= joint
            shared_wrong &= same
            decisions[i] = after
            alarm = scores(nc, scale)["five"] > cut["five"]
            shift.append(
                dict(
                    **base,
                    pixels=i,
                    pos=int(ok.sum()),
                    paired=int(joint.sum()),
                    before=pct(before),
                    after=pct(after[joint]),
                    lost=int((before & ~after[joint]).sum()),
                    gained=int((~before & after[joint]).sum()),
                    same_wrong=int(same.sum()),
                    same_before=pct(det[same]),
                    same_after=pct(after[same]),
                    fpr=pct(cn),
                    moved_fpr=pct(alarm),
                    moved_acc=pct(nc["pred"] == y),
                )
            )
        for label, subset in [("all_three", shared), ("same_wrong_class", shared_wrong)]:
            for i, alarm in decisions.items():
                common.append(
                    dict(
                        model=name,
                        attack=role,
                        subset=label,
                        pixels=i,
                        pos=int(subset.sum()),
                        tp=int(alarm[subset].sum()),
                        tpr=pct(alarm[subset]),
                    )
                )
        for group in ["C", "O", "U"]:
            subset = p == group
            mask = ok & subset
            position.append(
                dict(
                    **base,
                    group=group,
                    n=int(subset.sum()),
                    fp=int(cn[subset].sum()),
                    fpr=pct(cn[subset]),
                    pos=int(mask.sum()),
                    tp=int(det[mask].sum()),
                    tpr=pct(det[mask]),
                )
            )
        marks.append((p, ok, det))
    print(name, "scales", scale, "cut", cut["five"], flush=True)
    return rows, shift, position, common


def interval(marks):
    # Reuse each sampled clean image and all its paired conditions as a cluster.
    rng = np.random.default_rng(P["seed"])
    stats = {}
    for group in ["C", "O"]:
        take = marks[0][0] == group
        valid = np.stack([m[take] for _, m, _ in marks]).astype(float)
        hit = np.stack([(m & d)[take] for _, m, d in marks]).astype(float)
        n = valid.shape[1]
        weight = rng.multinomial(n, np.full(n, 1 / n), size=P["bootstrap_repeats"])
        den = valid @ weight.T
        require(den.min() > 0, "empty group")
        stats[group] = 100 * ((hit @ weight.T) / den).mean(0)
    diff = stats["O"] - stats["C"]
    return np.quantile(diff, [0.025, 0.975])


if __name__ == "__main__":
    metrics, paired, positions, marks, common = [], [], [], [], []
    models = sys.argv[1:] or list(C["models"])
    for name in models:
        a, b, c, d = evaluate(name, marks)
        metrics += a
        paired += b
        positions += c
        common += d
    common = pd.DataFrame(common)
    print(common.groupby(["subset", "attack", "pixels"]).tpr.mean().unstack().round(2))
    q, s, p = map(pd.DataFrame, (metrics, paired, positions))
    print(q.groupby(["method", "attack"]).tpr.mean().unstack().round(2).to_string())
    print(q.query("method=='five'").round(3).to_string(index=False))
    print(
        s.groupby(["pixels", "attack"])[
            ["before", "after", "fpr", "moved_fpr", "same_before", "same_after"]
        ]
        .mean()
        .round(2)
    )
    print(p.groupby("group")[["n", "pos", "tpr", "fpr"]].mean().round(2))
    if models == list(C["models"]):
        q.to_csv(DEST / "metrics.csv", index=False)
        s.to_csv(DEST / "shift.csv", index=False)
        common.to_csv(DEST / "same_images.csv", index=False)
        if (DST / "positions.txt").is_file():
            p.to_csv(DEST / "positions.csv", index=False)
            lo, hi = interval(marks)
            print("O - C", lo, hi)
            pd.DataFrame([dict(lo=lo, hi=hi)]).to_csv(DEST / "position_interval.csv", index=False)
