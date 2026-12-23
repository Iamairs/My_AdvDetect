"""Compare conditional calibration on independent SOC scenes; scores remain fixed."""

import sys
import numpy as np
import pandas as pd
import yaml
from common import OUT, HERE, DATA, MODELS, CFG, require, read_json, sha, split, threshold
from decision import fold_array
from evaluate import inputs, pct, family, auc, cut_for_roc
from self_reference import assemble, infer

RULE = yaml.safe_load((HERE / "conditional.yaml").read_text("utf8"))
LABELS = read_json(DATA / "conversion_manifest.json")["class_names"]
require(CFG["alpha"] == RULE["alpha"], "common operating level")


def group(tags, bounds):
    groups = {}
    for k in RULE["groups"]:
        if k == "global":
            groups[k] = np.zeros_like(tags["pred"])
        elif k == "prediction":
            groups[k] = tags["pred"]
        else:
            x = tags["view_spread"] if k == "spread" else -tags["margin"]
            groups[k] = np.searchsorted(bounds[k], x, side="right")
    return groups


def fit(input_tags, score, parts):
    models = []
    details = []
    for f in range(3):
        adapt = parts[(f + 2) % 3]
        ca = parts[(f + 1) % 3]
        levels = np.linspace(0, 1, RULE["quantile_bins"] + 1)[1:-1]
        local = -input_tags["margin"][adapt]
        bounds = dict(
            confidence=np.quantile(local, levels),
            confidence_pair=[np.quantile(local, RULE["pair_cut"])],
            spread=np.quantile(input_tags["view_spread"][adapt], levels),
        )
        assignments = group(input_tags, bounds)
        cuts = {}
        for k, labels in assignments.items():
            size = len(LABELS) if k == "prediction" else 1 + len(bounds.get(k, []))
            cuts[k] = {}
            for key, z in score.items():
                levels = []
                for b in range(size):
                    used = ca[labels[ca] == b]
                    finite = int(np.ceil((len(used) + 1) * (1 - CFG["alpha"]))) <= len(used)
                    cutoff = threshold(z[f][used]) if finite else np.inf
                    levels.append(cutoff)
                    details.append(
                        dict(
                            fold=f,
                            rule=k,
                            method=key,
                            bin=b,
                            n=len(used),
                            cut=cutoff,
                            minimum=bounds[k][b - 1] if k in bounds and b else np.nan,
                        )
                    )
                cuts[k][key] = np.array(levels)
        models.append((bounds, cuts))
    return models, details


def transform(tags, values, fold, models, relative=False):
    result = {(key, k): np.zeros(len(fold), bool) for key in RULE["scores"] for k in RULE["groups"]}
    if relative:
        result = {k: np.empty(len(fold), float) for k in result}
    for f, (bounds, cuts) in enumerate(models):
        ix = np.flatnonzero(fold == f)
        tags_fold = {k: v[ix] for k, v in tags.items()}
        group_id = group(tags_fold, bounds)
        for (key, k), alert in result.items():
            threshold_i = cuts[k][key][group_id[k]]
            if relative:
                require((threshold_i > 0).all(), "positive reference")
                alert[ix] = values[key][ix] / threshold_i
            else:
                alert[ix] = values[key][ix] > threshold_i
    return result


def rates(alarm, y, pred):
    row = {}
    for tag, ids in [("true", y), ("pred", pred)]:
        vals = [pct(alarm[ids == i]) for i in np.unique(ids)]
        row.update({tag + "_min": min(vals), tag + "_max": max(vals), tag + "_std": np.std(vals)})
    return row


def inspect(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    n = len(ok)
    parts = split(ev["scene"])
    f = fold_array(n, parts)
    z, flags, (param, cut, _, _) = assemble(s, ids, parts, n)
    tags = dict(pred=info["order"][:, 0], margin=s["margin"], view_spread=s["view_spread"])
    # A calibration query must use the scaling of its *target* fold, never its own held-out score.
    clean = {key: [] for key in RULE["scores"]}
    for j in range(3):
        vals, _ = infer(s, np.full(n, j), param, cut)
        for key in clean:
            clean[key].append(s["original"][:n] if key == "original" else vals[key])
    models, details = fit({k: w[:n] for k, w in tags.items()}, clean, parts)
    for row in details:
        row.update(model=name)
    decisions = transform(tags, z, f[ids], models)
    relative = transform(tags, z, f[ids], models, relative=True)
    for k in RULE["scores"]:
        require(np.array_equal(decisions[(k, "global")], flags[k]), "frozen baseline checks")
    rows = []
    groups = []
    controls = []
    for (method, rule), alert in decisions.items():
        a = alert[:n]
        ratio = relative[method, rule]
        require(np.array_equal(ratio > 1, alert), "threshold ratio")
        for var, keys in [("true", ev["label"]), ("pred", tags["pred"][:n])]:
            for label in range(len(LABELS)):
                ix = keys == label
                groups.append(
                    dict(
                        model=name,
                        method=method,
                        rule=rule,
                        field=var,
                        label=LABELS[label],
                        n=ix.sum(),
                        fp=a[ix].sum(),
                        fpr=pct(a[ix]),
                        wrong=(ix & ~ok).sum(),
                        wrong_fp=a[ix & ~ok].sum(),
                    )
                )
        for role, j in roles.items():
            if role == "normal":
                continue
            i = ids[j]
            hit = success[j]
            normal = a[i]
            detected = alert[j][hit]
            base = flags[method][j][hit]
            empirical = cut_for_roc(ratio[i])
            roc_alert = ratio[i] > empirical
            roc_groups = rates(roc_alert, ev["label"][i], tags["pred"][i])
            row = dict(
                model=name,
                method=method,
                rule=rule,
                condition=role,
                group=family(role),
                n=len(i),
                fpr=pct(normal),
                fp=normal.sum(),
                fpr_wrong=pct(normal[~ok[i]]),
                wrong_fp=normal[~ok[i]].sum(),
                pos=hit.sum(),
                tp=detected.sum(),
                tpr=pct(detected),
                gained=(~base & detected).sum(),
                lost=(base & ~detected).sum(),
                auc_raw=auc(z[method][i], z[method][j][hit]),
                auc_relative=auc(ratio[i], ratio[j][hit]),
                fpr5=pct(roc_alert),
                fpr5_wrong=pct(roc_alert[~ok[i]]),
                tpr5=pct(ratio[j][hit] > empirical),
                pred_max5=roc_groups["pred_max"],
                true_max5=roc_groups["true_max"],
            )
            row.update(rates(normal, ev["label"][i], tags["pred"][i]))
            rows.append(row)

    ext = read_json(OUT / "unseen_serials.json")
    for role in RULE["controls"]:
        p = OUT / "controls" / name / f"{role}.npz"
        require(sha(p) == read_json(p.with_suffix(".json"))["sha256"], "controls")
        d = dict(np.load(p))
        if role == "external":
            ff = np.array([r["fold"] for r in ext])
            y = np.array([r["idx"] for r in ext])
        else:
            ff = f[d["ids"]]
            y = ev["label"][d["ids"]]
        extras, _ = infer(d, ff, param, cut)
        values = dict(original=d["original"], **extras)
        outputs = transform({k: d[k] for k in tags}, values, ff, models)
        for (key, rule), alarm in outputs.items():
            wrong = d["pred"] != y
            controls.append(
                dict(
                    model=name,
                    method=key,
                    rule=rule,
                    condition=role,
                    n=len(y),
                    fp=alarm.sum(),
                    fpr=pct(alarm),
                    fpr_wrong=pct(alarm[wrong]),
                    fpr_right=pct(alarm[~wrong]),
                )
            )
    return rows, groups, controls, details


if __name__ == "__main__":
    studies = [inspect(m) for m in MODELS]
    for tag, block in zip(
        ["conditional", "conditional_class", "conditional_control", "conditional_cuts"],
        zip(*studies),
    ):
        q = pd.DataFrame([r for g in block for r in g])
        q.to_csv(OUT / f"{tag}.csv", index=False)
        if tag == "conditional":
            t = q.groupby(["group", "method", "rule"])[
                ["tpr", "fpr", "fpr_wrong", "pred_max", "true_max", "pred_std", "true_std"]
            ].mean()
            t.to_csv(OUT / f"{tag}_summary.csv")
            print(
                t.tpr.unstack(0)
                .join(t.loc["primary"][["fpr", "fpr_wrong", "true_max", "pred_max"]])
                .round(3)
                .to_string()
            )
        if tag == "conditional_cuts":
            print("calibration counts", q.groupby("rule").n.agg(["min", "max"]).to_string())
