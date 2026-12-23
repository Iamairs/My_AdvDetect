"""Recheck all reported five-view decisions from independent 13-position measurements."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import OUT, CFG, MODELS, read_json, require, sha, split
from evaluate import inputs


def replay(name, metrics, heads):
    ev, _, _, ids, roles, correct, success = inputs(name)
    parts = split(ev["scene"])
    normal_order = np.concatenate(parts)
    require(np.array_equal(np.sort(normal_order), np.arange(len(correct))), "partition")
    sets = [set(ev["scene"][i]) for i in parts]
    require(sum(map(len, sets)) == len(set.union(*sets)), "scene overlap")
    scales = np.zeros((len(correct), 2))
    cuts = np.zeros(len(correct))
    for f, held in enumerate(parts):
        item = next(a for a in heads if a["file"] == f"{name}_fold{f + 1}.npz")
        path = OUT / "heads" / item["file"]
        require(sha(path) == item["sha256"], path)
        with np.load(path, allow_pickle=False) as state:
            scales[held] = state["scale"]
            cuts[held] = state["cutoff"]
            require(float(state["alpha"]) == CFG["alpha"], "alarm rate")
    require((scales > 0).all() and (cuts > 0).all(), "calibration")
    neg = None
    rows = []
    for role, segment in roles.items():
        i = ids[segment]
        path = OUT / "orbit" / name / f"{role}.npz"
        require(sha(path) == read_json(path.with_suffix(".json"))["sha256"], path)
        with np.load(path) as a:
            both = np.stack([a["deep"][:, 0], a["output"][:, 0]], axis=1)
            peak = np.max(both / scales[i], axis=1)
            score = a["flips"][:, 0] + peak / (1 + peak)
        flag = score > cuts[i]
        if role == "normal":
            neg = score
            continue
        target = metrics.loc[(name, role)]
        clean = neg[i]
        success_scores = score[success[segment]]
        v = np.r_[clean, success_scores]
        label = np.r_[np.zeros(len(i)), np.ones(len(success_scores))]
        auc = roc_auc_score(label, v)
        line = np.sort(clean)[-1 - int(CFG["alpha"] * len(i))]
        detect_rate = 100 * np.mean(success_scores > line)
        tp = np.sum(flag & success[segment])
        fp = np.sum(clean > cuts[i])
        require(len(success_scores) == target.pos and len(i) == target.n, "denominator")
        require(tp == target.tp and fp == target.fp, "decision counts")
        require(abs(auc - target.auc) < 1e-5, "AUROC")
        require(abs(detect_rate - target.tpr5) < 1e-8, "ROC operating point")
        rows.append(
            dict(
                model=name,
                attack=role,
                tp=tp,
                fp=fp,
                pos=len(success_scores),
                n=len(i),
                auc=auc,
                auc_delta=auc - target.auc,
                tpr5=detect_rate,
            )
        )
    return rows


if __name__ == "__main__":
    frame = pd.read_csv(OUT / "self.csv")
    query = frame[frame.method == "self_consensus"].set_index(["model", "attack"])
    manifest = read_json(OUT / "heads" / "manifest.json")
    q = pd.DataFrame(r for m in MODELS for r in replay(m, query, manifest))
    require(len(q) == len(query), "all conditions")
    q.to_csv(OUT / "result_audit.csv", index=False)
    print(len(q), "conditions; max absolute AUROC error", abs(q.auc_delta).max())
