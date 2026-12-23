"""Recalibrate archived methods on identical normal folds. No changes to the trained models."""

import json
import hashlib
import numpy as np
import pandas as pd
import yaml

from common import (
    ROOT,
    HERE,
    OUT,
    CFG,
    PLAN,
    SUP,
    P,
    MODELS,
    require,
    sha,
    read_json,
    split,
    threshold,
)
from evaluate import inputs, family, auc, pct, cut_for_roc
from decision import fold_array

RULE = yaml.safe_load((HERE / "comparators.yaml").read_text("utf8"))
SOURCE = ROOT / RULE["source"]
require(sha(SOURCE / "binding.json") == RULE["binding"], "detector archive")
B = read_json(SOURCE / "binding.json")
TOKEN = hashlib.sha256(json.dumps(B, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()
require(RULE["mask"] == "intersection" and RULE["historical"] == B["config"]["methods"], "protocol")
require(sha(SUP) == B["source_files"][str(SUP)], "attack binding")
AUDIT = {}


def bound(p):
    require(sha(p) == B["source_files"][str(p)], p)
    return p


def saved(p):
    AUDIT[str(p.relative_to(ROOT))] = sha(p)
    return dict(np.load(p))


def standard(name, ev, ok):
    data = {tag: {} for tag in ev["roles"]}
    manifest = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    identity = read_json(ROOT / manifest["output_dir"] / f"{name}_binding.json")
    verified_files = set()
    for item in B["config"]["models"][name]["sources"]:
        root = ROOT / item
        cfg = read_json(bound(root / "evaluation_config.json"))
        require(sha(ROOT / cfg["checkpoint"]) == PLAN["models"][name]["checkpoint"], "weights")
        clean = saved(bound(root / "clean_scores.npz"))
        require(np.array_equal(clean["labels"], ev["label"]), "label order")
        require(
            np.array_equal(clean["predictions"], ev["predictions"][0]), "clean prediction order"
        )
        history = read_json(root / "evaluation.json")
        for key in cfg["methods"]:
            require(key not in data["normal"], "duplicated method")
            data["normal"][key] = clean[key].astype(float)
        for j, tag in enumerate(ev["roles"][1:], 1):
            path = next(
                q
                for u in cfg["archives"]
                if (q := ROOT / u / name / tag / "adv_images.npy").exists()
            )
            if path not in verified_files:
                require(sha(path) == identity["cache_sha256"][tag], path)
                verified_files.add(path)
            obs = saved(root / f"{tag}_scores.npz")
            require(np.array_equal(obs["predictions"], ev["predictions"][j]), "attack predictions")
            hit = ok & (ev["predictions"][j] != ev["label"])
            for key in cfg["methods"]:
                a = obs[key].astype(float)
                neg = data["normal"][key]
                record = next(
                    r
                    for r in history
                    if r["condition"] == tag and r["method"] == key and r["status"] == "complete"
                )
                require(int(record["num_successful_attacks"]) == hit.sum(), "archive count")
                require(
                    abs(auc(neg, a) - record["auroc_all_generated"]) < 1e-6,
                    f"{tag} {key} archive AUROC",
                )
                data[tag][key] = a
    require(all(set(row) == set(RULE["historical"]) for row in data.values()), "same methods")
    return data


def historical_l2(name, role, ids):
    seq = []
    for file in sorted((SOURCE / name / role).glob("batch_*.npz")):
        meta = read_json(file.with_suffix(".json"))
        require(meta["binding_token"] == TOKEN and meta["sha256"] == sha(file), file)
        seq.append(dict(np.load(file)))
    arrays = {key: np.concatenate([row[key] for row in seq]) for key in seq[0]}
    require(np.array_equal(arrays.pop("ids"), ids), "identical image order")
    pred = arrays.pop("predictions")
    require(set(arrays) == set(RULE["historical"]), "supplement methods")
    return {k: v.astype(float) for k, v in arrays.items()}, pred


def run(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    n = len(ok)
    parts = split(ev["scene"])
    order = fold_array(n, parts)
    old = standard(name, ev, ok)
    l2, normal_pred = historical_l2(name, "normal", np.arange(n))
    require(np.array_equal(normal_pred, ev["predictions"][0]), "clean equivalence")
    new = dict(np.load(OUT / f"{name}_self.npz"))
    rows = []
    for role, j in roles.items():
        if role == "normal":
            continue
        i = ids[j]
        if role in P["supplementary"]:
            neg = l2
            pos, pred = historical_l2(name, role, i)
            ref = np.load(SUP.parent / name / f"{role}_scores.npz")["predictions"]
            require(np.array_equal(pred, ref), "supplement input identity")
            both = success[j] & (pred != ev["label"][i])
            archived = (ok[i] & (pred != ev["label"][i])).sum()
        else:
            neg = old["normal"]
            pos = old[role]
            both = success[j]
            archived = both.sum()
        five = new["self_consensus_flag"][j][both]
        five_clean = new["self_consensus_flag"][i]
        for key in RULE["historical"] + RULE["current"]:
            if key in RULE["historical"]:
                clean = neg[key]
                attack = pos[key]
                boundaries = np.array([threshold(clean[parts[(f + 1) % 3]]) for f in range(3)])
                detected = attack > boundaries[order[i]]
                alert = clean[i] > boundaries[order[i]]
            else:
                clean = new[key][:n]
                attack = new[key][j]
                alert = new[key + "_flag"][i]
                detected = new[key + "_flag"][j]
            v = clean[i]
            a = attack[both]
            require(np.isfinite(v).all() and np.isfinite(attack).all(), key)
            line = cut_for_roc(v)
            rows.append(
                dict(
                    model=name,
                    method=key,
                    attack=role,
                    group=family(role),
                    attack_fitted=key in RULE["attack_fitted"],
                    n=len(i),
                    pos=both.sum(),
                    archived_pos=archived,
                    current_pos=success[j].sum(),
                    wrong=(~ok[i]).sum(),
                    fp=alert.sum(),
                    wrong_fp=alert[~ok[i]].sum(),
                    tp=detected[both].sum(),
                    tp_both=(five & detected[both]).sum(),
                    tp_five_only=(five & ~detected[both]).sum(),
                    tp_method_only=(~five & detected[both]).sum(),
                    missed_both=(~five & ~detected[both]).sum(),
                    fp_five_only=(five_clean & ~alert).sum(),
                    fp_method_only=(~five_clean & alert).sum(),
                    fpr=pct(alert),
                    fpr_wrong=pct(alert[~ok[i]]),
                    tpr=pct(detected[both]),
                    auc=auc(v, a),
                    tpr_all=pct(detected),
                    auc_all=auc(v, attack),
                    tpr5=pct(a > line),
                    fpr5=pct(v > line),
                )
            )
    print(name, "per-image predictions, source attacks and historical AUROCs verified", flush=True)
    return rows


if __name__ == "__main__":
    q = pd.DataFrame([row for m in MODELS for row in run(m)])
    paired = ["tp_both", "tp_five_only", "tp_method_only", "missed_both"]
    require((q[paired].sum(axis=1) == q.pos).all(), "paired totals")
    require((q.tp_both + q.tp_method_only == q.tp).all(), "paired recovery")
    for _, block in q.groupby(["model", "attack"]):
        five = block.loc[block.method == "self_consensus"].iloc[0]
        require((block.tp_both + block.tp_five_only == five.tp).all(), "five hits")
        require((block.fp + block.fp_five_only - block.fp_method_only == five.fp).all(), "five FP")
    q.groupby(["attack", "method"])[["pos", *paired, "fp_five_only", "fp_method_only"]].sum().to_csv(
        OUT / "comparator_paired.csv"
    )
    q.to_csv(OUT / "comparators.csv", index=False)
    (OUT / "comparator_inputs.json").write_text(
        json.dumps(AUDIT, indent=2, ensure_ascii=False), "utf8"
    )
    cols = ["fpr", "fpr_wrong", "tpr", "auc", "tpr5", "fpr5", "tpr_all", "auc_all"]
    t = q.groupby(["group", "method"])[cols].mean()
    t.to_csv(OUT / "comparator_summary.csv")
    q.groupby(["attack", "method"])[cols].mean().to_csv(OUT / "comparator_by_attack.csv")
    print(
        t.tpr.unstack(0)
        .join(t.loc["primary"][["fpr", "fpr_wrong", "auc", "tpr5"]])
        .round(4)
        .to_string()
    )
