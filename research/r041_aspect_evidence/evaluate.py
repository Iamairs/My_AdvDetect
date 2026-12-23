"""Evaluate at a common diagnostic ROC operating point AND independent calibration."""

import sys
import csv
import numpy as np
import pandas as pd
from common import (
    P,
    CFG,
    CONFIG,
    OUT,
    SUP,
    MODELS,
    HERE,
    sha,
    read_json,
    require,
    layout,
    verified,
    split,
    circular,
)
from analyze import auc, pct, levels
from response import changestats


def cut_for_roc(z):
    # Highest TPR at empirical FPR <= alpha. Strict comparison, tied scores stay together.
    k = len(z) - int(np.floor(CFG["alpha"] * len(z))) - 1
    return np.partition(z, k)[k]


def inputs(name):
    src, _, ev, _, _ = verified(name)
    manifest = read_json(OUT / f"{name}_scores.json")
    require(manifest["settings"] == sha(CONFIG), "protocol")
    for filename, h in manifest["hashes"].items():
        path = (HERE if filename.endswith(".py") else OUT) / filename
        require(sha(path) == h, path)
    scores = dict(np.load(OUT / f"{name}_scores.npz"))
    info = dict(np.load(OUT / f"{name}_info.npz"))
    m = len(src["cal_logits"])
    with np.load(OUT / f"{name}_views.npz") as pack:
        views = pack["views"]
    calibrated = {
        k: np.r_[np.full(m, manifest["scaling"][k]), scores[k]] for k in ("original", "estimated")
    }
    updated = changestats(
        np.vstack([src["cal_logits"], info["distribution"]]), views, m, calibrated
    )
    scores.update({k: z[m:] for k, z in updated.items()})
    ids, roles = layout(ev)
    require(np.array_equal(info["ids"], ids), "order")
    y = ev["label"]
    pred = info["order"][:, 0]
    require(
        np.array_equal(pred[: ev["predictions"].size], ev["predictions"].ravel()), "predictions"
    )
    correct = pred[roles["normal"]] == y
    success = correct[ids] & (pred != y[ids])
    with (SUP.parent / "metrics.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["model"] == name:
                j = roles[row["attack"]]
                # This round always infers in batches of 16. The old supplement used 32.
                # Verify the archived denominator separately and report the difference.
                orig = dict(np.load(SUP.parent / name / f"{row['attack']}_scores.npz"))
                require(np.array_equal(orig["ids"], ids[j]), "supplement order")
                archived = correct[ids[j]] & (orig["predictions"] != y[ids[j]])
                require(int(row["num_successful_attacks"]) == archived.sum(), "legacy count")
                require(int(row["num_clean_correct"]) == correct[ids[j]].sum(), name)
    return ev, scores, info, ids, roles, correct, success


def family(role):
    return next(key for key in ["primary", "secondary", "supplementary"] if role in P[key])


def outcomes(name, ev, scores, info, ids, roles, ok, success):
    parts = split(ev["scene"])
    n = len(ok)
    cut = {key: levels(z[:n], parts) for key, z in scores.items()}
    flags = {key: z > cut[key][ids] for key, z in scores.items()}
    ref = flags["original"]
    rows = []
    angle = []
    decisions = []
    for role, j in roles.items():
        # Both sides evaluated on the same original indices. No attack enters threshold().
        i = ids[j]
        mask = success[j] if role != "normal" else np.ones(n, bool)
        for est in ["mode", "shape_nn", "inferred"]:
            err = circular(info[est][j][mask], ev["az"][i[mask]])
            angle.append(
                dict(
                    model=name,
                    attack=role,
                    estimator=est,
                    n=len(err),
                    median=np.median(err),
                    p90=np.quantile(err, 0.9),
                    within15=pct(err <= 15),
                    within30=pct(err <= 30),
                )
            )
        if role == "normal":
            continue
        for key, z in scores.items():
            neg = z[i]
            pos = z[j][mask]
            wrong = ~ok[i]
            fp = flags[key][i]
            tp = flags[key][j][mask]
            a = ref[j][mask]
            t = cut_for_roc(neg)
            roc = pos > t
            roc_fp = neg > t
            rt = cut_for_roc(scores["original"][i])
            roc_orig = scores["original"][j][mask] > rt
            rows.append(
                dict(
                    model=name,
                    attack=role,
                    family=family(role),
                    method=key,
                    n=len(i),
                    n_wrong=wrong.sum(),
                    pos=mask.sum(),
                    fp=fp.sum(),
                    wrong_fp=fp[wrong].sum(),
                    fpr=pct(fp),
                    fpr_wrong=pct(fp[wrong]),
                    fpr_correct=pct(fp[~wrong]),
                    tp=tp.sum(),
                    tpr=pct(tp),
                    auc=auc(neg, pos),
                    auc_wrong=auc(neg[wrong], pos),
                    tpr_all=pct(flags[key][j]),
                    auc_all=auc(neg, z[j]),
                    tpr5=pct(roc),
                    fpr5=pct(roc_fp),
                    wrong_fpr5=pct(roc_fp[wrong]),
                    gained=(tp & ~a).sum(),
                    lost=(a & ~tp).sum(),
                    roc_gained=(roc & ~roc_orig).sum(),
                    roc_lost=(~roc & roc_orig).sum(),
                    wrong_recovered=(ref[i] & ~fp & wrong).sum(),
                    wrong_new=(~ref[i] & fp & wrong).sum(),
                )
            )
        if role in P["primary"]:
            for key in P["statistics"]["panel_methods"]:
                v = flags[key][j]
                use = np.flatnonzero(mask & (v != ref[j]))
                for r in use:
                    idx = i[r]
                    k = j.start + r
                    decisions.append(
                        dict(
                            model=name,
                            method=key,
                            attack=role,
                            id=idx,
                            change="gain" if v[r] else "loss",
                            true=ev["label"][idx],
                            pred=info["order"][k, 0],
                            az=ev["az"][idx],
                            base=scores["original"][k],
                            old_cut=cut["original"][idx],
                            score=scores[key][k],
                            cut=cut[key][idx],
                            estimated_az=info["mode"][k],
                            view=scores["view"][k],
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{name}_metrics.csv", index=False)
    pd.DataFrame(angle).to_csv(OUT / f"{name}_angles.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / f"{name}_flips.csv", index=False)
    pd.DataFrame(cut).to_csv(OUT / f"{name}_thresholds.csv", index=False)
    return table


def summarize(q):
    prefix = [
        "fpr",
        "fpr_wrong",
        "fpr_correct",
        "auc",
        "auc_wrong",
        "tpr5",
        "tpr",
        "auc_all",
        "tpr_all",
        "wrong_fpr5",
    ]
    groups = q.groupby(["family", "method"])[prefix].mean()
    groups.to_csv(OUT / "summary.csv")
    q.groupby(["model", "family", "method"])[prefix].mean().to_csv(OUT / "by_model.csv")
    q.groupby(["attack", "method"])[prefix].mean().to_csv(OUT / "by_attack.csv")
    q.to_csv(OUT / "metrics.csv", index=False)
    for label in ["angles", "flips"]:
        pd.concat(
            [pd.read_csv(OUT / f"{name}_{label}.csv") for name in MODELS], ignore_index=True
        ).to_csv(OUT / f"{label}.csv", index=False)
    print(groups.loc["primary"].round(4).to_string())


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        q = outcomes(name, *inputs(name))
        print(name, flush=True)
        print(
            q[(q.family == "primary") & q.method.isin(P["statistics"]["panel_methods"])]
            .groupby("method")[["fpr", "fpr_wrong", "auc", "tpr5", "tpr"]]
            .mean()
            .round(4)
        )
    if all((OUT / f"{name}_metrics.csv").exists() for name in MODELS):
        summarize(
            pd.concat(
                [pd.read_csv(OUT / f"{name}_metrics.csv") for name in MODELS], ignore_index=True
            )
        )
