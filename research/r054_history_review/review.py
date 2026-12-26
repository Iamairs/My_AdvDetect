"""在共同覆盖范围内复查历史读数，不重拟合检测器或调整工作点。"""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from archive054 import AUDIT, CFG, HERE, ROOT, TAGS, collect, require, same, source_table


def compare(pos, neg):
    """Direct pair counting, checked against the independently ranked ROC."""
    require(len(pos) > 0 and len(neg) > 0, "empty comparison")
    require(np.isfinite(pos).all() and np.isfinite(neg).all(), "non-finite score")
    pair = (pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)
    expected = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    require(abs(pair.mean() - expected) < 1e-12, "tie handling")
    return pair


def align(normal, attack):
    ids = normal["ids"]
    require(np.all(np.diff(ids) > 0), "normal ID order")
    idx = np.searchsorted(ids, attack["ids"])
    require(np.all(idx < len(ids)), "missing normal ID")
    same(
        attack,
        {k: v[idx] for k, v in normal.items() if k in ("ids", "label", "scene", "fold")},
        ["ids", "label", "scene", "fold"],
    )
    y = attack["label"]
    wrong = normal["pred"][idx] != y
    original = ~wrong & (attack["historical_pred"] != y) & (attack["old_pred"] != y)
    require(np.array_equal(original, attack["success"]), "historical success definition")
    use = original & (attack["pred"] != y)
    for key in ("historical_pred", "old_pred"):
        require(np.array_equal(attack[key][use], attack["pred"][use]), "retained wrong class")
    return idx, wrong, use


def resample(pair, p, n, weights):
    # All conditions use the same scene draws on both sides of every pair.
    by_scene = np.zeros((weights.shape[1], len(n)))
    np.add.at(by_scene, p, pair)
    w_neg = weights[:, n]
    denom = (weights @ np.bincount(p, minlength=weights.shape[1])) * w_neg.sum(1)
    require(np.all(denom > 0), "empty resampled group")
    return ((weights @ by_scene) * w_neg).sum(1) / denom


def paired_counts(a, b):
    return dict(
        both=int((a & b).sum()),
        first_only=int((a & ~b).sum()),
        second_only=int((~a & b).sum()),
        neither=int((~a & ~b).sum()),
    )


def analyze():
    rec, score, extra, quant, cuts, verify = collect()
    normal = rec["normal"]
    names, scene = np.unique(normal["scene"], return_inverse=True)
    rng = np.random.default_rng(CFG["seed"])
    draws = rng.multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=CFG["draws"]
    ).astype(float)
    details, saved, bootstrap = [], [], {}
    for tag in ["normal", "external"] + TAGS:
        a = rec[tag]
        if tag in ("normal", "external"):
            controls = a["pred"] != a["label"]
            sets = {
                "all": np.ones(len(controls), dtype=bool),
                "wrong": controls,
                "correct": ~controls,
            }
            for index, label in CFG["external_classes"].items():
                sets[label] = a["label"] == index
                sets[label + "_correct"] = sets[label] & ~controls
        else:
            i = TAGS.index(tag)
            idx, wrong, use = align(normal, a)
            n, nw = CFG["normal_counts"][2:] if tag in quant else CFG["normal_counts"][:2]
            require((len(idx), wrong.sum()) == (n, nw), tag)
            require(
                (a["success"].sum(), use.sum()) == (CFG["historical"][i], CFG["still_wrong"][i]),
                tag,
            )
            sets = {"still": use}
            if tag in quant:
                sets["common"] = use & quant[tag]
                require(
                    sets["common"].sum() == CFG["also_wrong_q8"][CFG["supplement"].index(tag)], tag
                )
        for subset, mask in sets.items():
            flags = {m: score[tag][m][mask] > cut for m, cut in cuts.items()}
            for name, flag in flags.items():
                saved.append(
                    dict(
                        tag=tag,
                        subset=subset,
                        method=name,
                        threshold=cuts[name],
                        n=len(flag),
                        hits=int(flag.sum()),
                        rate=flag.mean(),
                        **paired_counts(flags["feature_mse"], flag),
                    )
                )
            if tag in ("normal", "external"):
                continue
            matched = (
                (a["label"][mask, None] == normal["label"][idx[wrong]])
                & (a["pred"][mask, None] == normal["pred"][idx[wrong]])
                & (a["scene"][mask, None] != normal["scene"][idx[wrong]])
            )
            for name, values in score[tag].items():
                clean_scores = (
                    extra[name] if tag in quant and name in extra else score["normal"][name]
                )
                pairs = compare(values[mask], clean_scores[idx])
                restricted = pairs[:, wrong]
                require(
                    np.array_equal(restricted, compare(values[mask], clean_scores[idx[wrong]])),
                    name,
                )
                group = "six" if tag in CFG["six"] else tag + "_" + subset
                boot = resample(restricted, scene[idx[mask]], scene[idx[wrong]], draws)
                bootstrap.setdefault((group, name), []).append(boot)
                details.append(
                    dict(
                        tag=tag,
                        subset=subset,
                        group=group,
                        method=name,
                        positive=mask.sum(),
                        negative=len(idx),
                        wrong=wrong.sum(),
                        wrong_scenes=len(np.unique(scene[idx[wrong]])),
                        all_auc=pairs.mean(),
                        wrong_auc=restricted.mean(),
                        matched_pos=matched.any(1).sum(),
                        matched_pairs=matched.sum(),
                        matched_win=restricted[matched].mean() if matched.any() else np.nan,
                    )
                )
    detail, decisions = pd.DataFrame(details), pd.DataFrame(saved)
    rows = []
    for (group, method), block in detail.groupby(["group", "method"], sort=False):
        require(len(block) == (6 if group == "six" else 1), "incomplete conditions")
        dist = np.mean(bootstrap[(group, method)], axis=0)
        lo, hi = np.quantile(dist, [0.025, 0.975])
        rows.append(
            dict(
                group=group,
                method=method,
                conditions=len(block),
                positive=block.positive.sum(),
                negative=block.negative.iloc[0],
                wrong=block.wrong.iloc[0],
                all_auc=block.all_auc.mean(),
                wrong_auc=block.wrong_auc.mean(),
                lo=lo,
                hi=hi,
                matched_pos=block.matched_pos.sum(),
                matched_pairs=block.matched_pairs.sum(),
                matched_win=block.matched_win.mean(skipna=False),
            )
        )
    overall = pd.DataFrame(rows)
    base = np.mean(bootstrap[("six", "kernel_all_share")], axis=0)
    diff = np.mean(bootstrap[("six", "feature_mse")], axis=0) - base
    verify_history(verify, overall, decisions)
    return detail, decisions, overall, np.quantile(diff, [0.025, 0.975])


def verify_history(verify, overall, decisions):
    macro = overall.set_index(["group", "method"])
    for row in source_table("errors/natural_macro.csv", verify):
        if row["reference"] == "normal":
            col = "wrong_auc" if row["match"] == "all" else "matched_win"
            value = macro.loc[("six", row["method"]), col]
            require(abs(value - float(row["auc"])) < 1e-12, row)
    for row in source_table("errors/separation.csv", verify):
        if row["reference"] != "normal" or row["outcome"] not in ("covered", "covered_wrong"):
            continue
        key = (row["tag"] + "_" + row["subset"], row["method"])
        if key in macro.index:
            col = "all_auc" if row["outcome"] == "covered" else "wrong_auc"
            require(abs(macro.loc[key, col] - float(row["auroc"])) < 1e-12, row)
    working = decisions.set_index(["tag", "subset", "method"])
    for row in source_table("complete/summary.csv", verify):
        for tag in ("normal", "external"):
            key = (tag, "all", row["method"])
            if key in working.index:
                require(working.loc[key, "hits"] == int(row["fp_" + tag]), key)
    for row in source_table("complete/quantization.csv", verify):
        key = (row["tag"], row["subset"], row["method"])
        if key in working.index:
            require(working.loc[key, "hits"] == int(row["before"]), key)


if __name__ == "__main__":
    detail, decisions, overall, interval = analyze()
    out = ROOT / CFG["output"]
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in [("by_condition", detail), ("fixed", decisions), ("groups", overall)]:
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8")
    audit = dict(
        inputs=AUDIT,
        weight=CFG["weight"],
        data=CFG["manifest"],
        mse_minus_share_ci=interval.tolist(),
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [*HERE.glob("*.py"), HERE / "protocol.yaml"]
        },
        tables={p.name: sha256(p.read_bytes()).hexdigest() for p in out.glob("*.csv")},
    )
    (out / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        len(AUDIT), "source files;", len(detail), "comparisons;", len(decisions), "fixed decisions"
    )
    print("paired 95% interval for six-condition AUROC difference", interval)
