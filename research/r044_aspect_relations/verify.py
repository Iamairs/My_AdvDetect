"""独立重算阈值、计数、排名指标、主分数与场景配对结果。"""

import argparse
from math import ceil, floor
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from settings import (
    DEST,
    HERE,
    LEVELS,
    MODELS,
    OPT,
    OUT,
    P,
    PLAN,
    PRIOR,
    REF,
    SUP,
    TAGS,
    bound_pack,
    capture_identity,
    checked,
    json_write,
    read_json,
    require,
    role_file,
    sha,
)
from catalog import DEC15, FIVE, ITEMS
from reports_io import CONTROL, EXTRA, FOLLOWUP, GROUPS, check_run, layout, read
from common import verified


def csv(label, name=None):
    return pd.read_csv(
        (DEST / name if name else DEST) / (label + ".csv"),
        encoding="utf-8-sig",
        float_precision="round_trip",
    )


def close(a, b, epsilon=1e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=epsilon, equal_nan=True)


def auc(negative, positive):
    return roc_auc_score(
        np.r_[np.zeros(len(negative)), np.ones(len(positive))], np.r_[negative, positive]
    )


def verify_calibration(name, c, score, flags):
    fitdata = read(name, "calibration_scores")
    table = csv("calibration", name).set_index(["method", "fold"])
    require(len(table) == 3 * len(score), "cutoffs")
    normal = np.flatnonzero(c["role"] == "normal")
    for f in range(3):
        fit, cal = (fitdata[k + "_" + str(f)] for k in ("fit", "cal"))
        require(np.array_equal(fit, normal[c["fold"][normal] == (f + 2) % 3]), "fit")
        require(np.array_equal(cal, normal[c["fold"][normal] == (f + 1) % 3]), "cal")
        scenes = [set(c["scene"][pick]) for pick in [fit, cal, c["fold"] == f]]
        require(sum(map(len, scenes)) == len(set.union(*scenes)), "scene overlap")
        for key, z in score.items():
            ref = fitdata[f"{key}_{f}"]
            line = np.sort(ref)[ceil((len(cal) + 1) * (1 - OPT["fpr"])) - 1]
            row = table.loc[(key, f)]
            require(
                row.threshold == line and len(ref) == len(cal) == row.cal and row.fit == len(fit),
                (key, f, "threshold"),
            )
            if key not in [
                FIVE,
                "raw",
                "rel_ridge",
                "rel_joint",
                "rel_balanced_ridge",
            ] and not key.startswith("ridge_aznull"):
                require(np.array_equal(ref, z[cal]), (key, f, "calibration source"))
            test = c["fold"] == f
            require(np.array_equal(z[test] > line, flags[key][test]), (key, f, "decision"))
    return table


def reference_scores(name, c, idx, score):
    src, bank, ev, keep, _ = verified(name)
    np.testing.assert_array_equal(c["label"][idx["normal"]], ev["label"])
    np.testing.assert_array_equal(c["az"][idx["normal"]], ev["az"])
    prof = read(name, "profiles")
    par = read(name, "parameters")
    curve = read(name, "curves")
    stamp = capture_identity(name)
    rng = np.random.default_rng(EXTRA["checks_seed"])
    n = 0
    for tag, j in idx.items():
        path = role_file(name, tag)
        meta = read_json(path.with_suffix(".json"))
        require(
            meta["source"] == stamp and meta["checkpoint"] == PLAN["models"][name]["checkpoint"],
            tag,
        )
        data = bound_pack(path)
        require(np.array_equal(c["pred"][j], data["logits"].argmax(1)), tag)
        for k in LEVELS:
            e = data["energy_" + k]
            close(e[:, 0], score["curvature_" + k][j])
            if k in ["late", "logits"]:
                suffix = "" if k == "late" else "_out"
                peak = e.max(1)
                close(peak, score["curvature_peak" + suffix][j])
                close(e.mean(1), score["curvature_mean" + suffix][j])
                close(
                    peak / np.maximum(e.sum(1), OPT["curvature"]["floor"]),
                    score["curvature_focus" + suffix][j],
                )
        close(data["first_late"], score["first_late"][j])
        close(
            score["relative_late"][j],
            data["energy_late"][:, 0] / np.maximum(data["first_late"], OPT["curvature"]["floor"]),
        )
        require(score["relative_late"][j].max() <= 1 + 1e-11, "Cauchy inequality")
        for u in rng.choice(len(j), EXTRA["checks_per_role"], replace=False):
            i = j[u]
            az = c["az"][i]
            delta = np.abs(bank["az"] - az)
            dist = np.minimum(delta, 360 - delta)
            nearest = np.lexsort((np.arange(len(dist)), dist))[: OPT["relations"]["neighbors"]]
            ref = nearest[np.argsort(bank["groups"][nearest], kind="stable")]
            np.testing.assert_array_equal(ref, prof["references"][i])
            vectors = []
            costs = []
            cls = c["pred"][i]
            for z, k in enumerate(LEVELS[:3]):
                v = data[k][u]
                x = (v - bank[f"mean{z}"]) @ bank[f"proj{z}"]
                distances = np.linalg.norm(bank[f"lib{z}"][ref] - x[None, :], axis=1)
                vectors.append(distances)
                theta = np.deg2rad(bank["az"][bank["groups"] == cls].astype(float))
                w = np.arange(1, OPT["curves"]["harmonics"] + 1)

                def features(t):
                    a = t[:, None] * w
                    return np.c_[np.ones(len(t)), np.cos(a), np.sin(a)]

                a = features(theta)
                penalty = np.sqrt(OPT["curves"]["ridge"]) * np.eye(a.shape[1])[1:]
                y = src[f"train{z}"][keep][bank["groups"] == cls].astype(float)
                coef = np.linalg.lstsq(
                    np.vstack([a, penalty]),
                    np.vstack([y, np.zeros((len(penalty), y.shape[1]))]),
                    rcond=None,
                )[0]
                close(coef, curve[f"coef_{cls}_{z}"], 1e-7)
                samples = features(np.deg2rad(np.arange(0, 360, OPT["curves"]["step_deg"]))) @ coef
                costs.append(np.sum((samples - v) ** 2, axis=1) / np.var(y, axis=0).sum())
            costs = np.array(costs)
            gap = costs.mean(0).min() - costs.min(1).mean()
            close(gap, score["curve_gap"][i], 1e-7)
            close(1 - np.corrcoef(vectors[0], vectors[2])[0, 1], score["rel_pearson"][i], 1e-7)
            close(1 - spearmanr(vectors[0], vectors[2]).statistic, score["rel_rank"][i], 1e-7)
            n += 1
    for f in range(3):
        fit = idx["normal"][c["fold"][idx["normal"]] == (f + 2) % 3]
        test = c["fold"] == f
        # Independently solve the centered multi-output regression.
        x, y = prof["early"], prof["deep"]
        a, b = x[fit].mean(0), y[fit].mean(0)
        mat = x[fit] - a
        coef = np.linalg.solve(
            mat.T @ mat + OPT["relations"]["ridge"] * np.eye(mat.shape[1]), mat.T @ (y[fit] - b)
        )
        close(coef.T, par[f"fold{f}_rel_ridge_coef"])
        close(np.mean(((x[test] - a) @ coef + b - y[test]) ** 2, 1), score["rel_ridge"][test])
    return n


def verify_model(name):
    check_run(name)
    c = read(name, "context")
    idx = layout(c)
    z = read(name, "scores")
    flag = read(name, "flags")
    require(set(z) == set(flag), "saved methods")
    lines = verify_calibration(name, c, z, flag)
    sampled = reference_scores(name, c, idx, z)
    q = csv("metrics", name).set_index(["method", "attack"])
    ext = csv("external", name).set_index("method")
    table = csv("metrics")
    copied = table[(table.model == name) & table.method.isin(z)].set_index(["method", "attack"])
    require(len(q) == len(copied) == len(z) * len(TAGS), name)
    for k in q.select_dtypes("number").columns:
        close(q[k], copied.loc[q.index, k])
    pos = 0
    for tag in TAGS:
        allj = idx[tag]
        i = c["ids"][allj]
        wrong = c["pred"][i] != c["label"][i]
        mask = ~wrong & (c["pred"][allj] != c["label"][allj])
        if tag in P["supplementary"]:
            with np.load(SUP.parent / name / (tag + "_scores.npz")) as historical:
                require(np.array_equal(historical["ids"], i), "historical pairing")
                mask &= historical["predictions"] != c["label"][i]
        require(np.array_equal(mask, c["success"][allj]), (name, tag, "success definition"))
        j = allj[mask]
        pos += len(j)
        for key, x in z.items():
            row = q.loc[(key, tag)]
            a, b = flag[key][i], flag[key][j]
            expected = dict(
                n=len(i),
                pos=len(j),
                wrong=wrong.sum(),
                wrong_fp=a[wrong].sum(),
                tp=b.sum(),
                fp=a.sum(),
                tp_five_only=(flag[FIVE][j] & ~b).sum(),
                tp_method_only=(~flag[FIVE][j] & b).sum(),
                fp_five_only=(flag[FIVE][i] & ~a).sum(),
                fp_method_only=(~flag[FIVE][i] & a).sum(),
            )
            require(all(row[k] == v for k, v in expected.items()), (key, tag, "raw counts"))
            diag = np.sort(x[i])[::-1][floor(len(i) * OPT["fpr"])]
            v = dict(
                tpr=b.mean() * 100,
                fpr=a.mean() * 100,
                fpr_wrong=a[wrong].mean() * 100,
                auc=auc(x[i], x[j]),
                auc_all=auc(x[i], x[allj]),
                tpr_all=flag[key][allj].mean() * 100,
                tpr5=(x[j] > diag).mean() * 100,
                fpr5=(x[i] > diag).mean() * 100,
                auc_fold=np.mean(
                    [auc(x[i[c["fold"][i] == f]], x[j[c["fold"][j] == f]]) for f in range(3)]
                ),
            )
            close(np.array(list(v.values())), np.array([row[k] for k in v]))
    e = idx["external"]
    for k, a in flag.items():
        require(ext.loc[k, "fp"] == a[e].sum() and ext.loc[k, "n"] == len(e), k)
        close(ext.loc[k, "fpr"], 100 * a[e].mean())
    print(
        name,
        len(q),
        "independent rows",
        len(lines),
        "thresholds",
        sampled,
        "angle and distance checks",
        flush=True,
    )
    return dict(
        cells=len(q),
        success=pos,
        calibrations=len(lines),
        references=sampled,
        normal=len(idx["normal"]),
        external=len(e),
        scenes=len(np.unique(c["scene"])),
        fold_counts=np.bincount(c["fold"][idx["normal"]]).tolist(),
    )


def prior_shift_protocol(name, c, idx, ctx, flag, shifted):
    """Replay the earlier r041 shifted panel before the extra CW / DeepFool intersection."""
    reference = pd.read_csv(OUT / "location_pairs.csv", encoding="utf-8-sig")
    reference = reference[reference.model == name].set_index(["attack", "method"])
    out = []
    for tag in [*P["primary"], *P["supplementary"]]:
        j = idx[tag]
        i = c["ids"][j]
        orig = (c["pred"][i] == c["label"][i]) & (c["pred"][j] != c["label"][j])
        shared = orig & (ctx["pred"][j] != c["label"][j])
        both = shared & (ctx["pred"][i] == c["label"][i])
        tightened = ctx["strict"][j]
        require(np.array_equal(both & c["success"][j], tightened), "common success")
        if tag in P["primary"]:
            require(np.array_equal(both, tightened), tag)
        for key, old in [(FIVE, "plain"), ("maximum", "scan")]:
            row = reference.loc[(tag, old)]
            require(row.all_shared == shared.sum() and row.shared == both.sum(), tag)
            before, after = flag[key][j][both], shifted[key][j][both]
            close([row.before, row.after], 100 * np.array([before.mean(), after.mean()]))
            close(
                [row.fp_before, row.fp_after],
                100 * np.array([flag[key][i].mean(), shifted[key][i].mean()]),
            )
            require(
                (~before & after).sum() == row.gained and (before & ~after).sum() == row.lost, key
            )
            out.append(
                dict(
                    model=name,
                    attack=tag,
                    method=key,
                    prior_n=int(both.sum()),
                    current_n=int(tightened.sum()),
                    excluded=int((both & ~tightened).sum()),
                    prior_before=row.before,
                    prior_after=row.after,
                    current_before=(
                        100 * flag[key][j][tightened].mean() if tightened.any() else np.nan
                    ),
                    current_after=(
                        100 * shifted[key][j][tightened].mean() if tightened.any() else np.nan
                    ),
                )
            )
    return out


def check_paired_tables():
    q = csv("shift_paired")
    n = csv("shift_normal")
    s = csv("shift_summary")
    k = len(CONTROL["shifted_methods"] + EXTRA["shift_controls"])
    require(len(q) == len(MODELS) * k * len(TAGS) and len(n) == len(MODELS) * k, "shift panels")
    require(len(s) == (len(MODELS) + 1) * k * (len(TAGS) + 4), "shift summaries")
    require(not s.duplicated(["model", "attack", "method"]).any(), "unique summary")
    for name in MODELS:
        for combined, source, cols in [
            (q, "shift_paired", ["attack", "method"]),
            (n, "shift_normal", ["method"]),
            (csv("shift_peaks"), "shift_peaks", ["level", "attack"]),
        ]:
            u = combined[combined.model == name].set_index(cols).sort_index()
            v = csv(source, name).set_index(cols).sort_index()
            require(u.index.is_unique and u.index.equals(v.index), source)
            close(u.select_dtypes("number").to_numpy(), v.select_dtypes("number").to_numpy())
    for line in s.itertuples():
        chosen = GROUPS.get(line.attack, [line.attack])
        h = q[(q.method == line.method) & q.attack.isin(chosen)]
        j = n[n.method == line.method]
        if line.model != "macro":
            h = h[h.model == line.model]
            j = j[j.model == line.model]
        require(line.cells == len(h) and line.valid == (h.n > 0).sum(), line.Index)
        require(line.original == line.n + line.clean_wrong + line.attack_correct, "partition")
        for a in [
            "original",
            "before",
            "after",
            "gained",
            "lost",
            "n",
            "both",
            "neither",
            "clean_wrong",
            "attack_correct",
        ]:
            require(getattr(line, a) == h[a].sum(), a)
        for a in ["before_rate", "after_rate", "delta"]:
            close(getattr(line, a), np.mean(h[a].to_numpy()))
        close([line.fpr_before, line.fpr_after], [j.before_rate.mean(), j.after_rate.mean()])
    return len(s)


def verify_normal(name):
    """Independently apply original fold cuts to all normal observation vectors."""
    config = yaml.safe_load((HERE / "normal_checks.yaml").read_text("utf-8"))
    methods = config["methods"]
    tags = config["captured"] + config["conditions"]
    n = OPT["normal_n"]
    regular = np.arange(n)
    c = read(name, "context")
    require(np.array_equal(np.flatnonzero(c["role"] == "normal"), regular), name)
    fold = c["fold"][:n]
    y = c["label"][:n]
    b = read(name, "flags", methods)
    lines = csv("calibration", name).set_index(["method", "fold"])
    q = csv("normal_checks", name).set_index(["condition", "method"]).sort_index()
    all_q = csv("normal_checks")
    glob = all_q[all_q.model == name].set_index(["condition", "method"]).sort_index()
    require(
        len(q) == len(methods) * len(tags) and q.index.is_unique and glob.index.equals(q.index),
        name,
    )
    close(q.select_dtypes("number").to_numpy(), glob.select_dtypes("number").to_numpy())
    prior = pd.read_csv(OUT / "self_controls.csv", encoding="utf-8-sig")
    prior = prior[prior.model == name].set_index(["condition", "method"])
    shift = csv("shift_normal", name).set_index("method")
    verification = 0
    for tag in tags:
        if tag in config["captured"]:
            z = read(name, "scores" if tag == "normal" else "shift_scores", methods)
            scores = {k: x[:n] for k, x in z.items()}
            pred = (
                c["pred"][:n]
                if tag == "normal"
                else read(name, "shift_context", ["pred"])["pred"][:n]
            )
        else:
            path = DEST / name / "normal" / (tag + ".npz")
            meta = read_json(path.with_suffix(".json"))
            require(
                meta["condition"] == tag
                and meta["model"] == name
                and meta["checkpoint"] == PLAN["models"][name]["checkpoint"],
                tag,
            )
            for filename, digest in meta["code"].items():
                root = HERE if (HERE / filename).is_file() else PRIOR
                require(sha(root / filename) == digest, filename)
            packet = bound_pack(path)
            pred = packet["logits"].argmax(1)
            p = OUT / "controls" / name / (tag + ".npz")
            require(meta["source"] == sha(p), tag)
            previous = bound_pack(p)
            np.testing.assert_array_equal(pred, previous["pred"])
            scores = read(name, "normal/scores_" + tag)
            require(set(scores) == set(methods), tag)
            for key in ["first_late", *["curvature_" + layer for layer in LEVELS]]:
                close(scores[key], packet[key])
            close(scores["original"], previous["original"])
            close(
                scores["relative_late"],
                packet["curvature_late"]
                / np.maximum(packet["first_late"], OPT["curvature"]["floor"]),
            )
            require(np.max(scores["relative_late"]) <= 1 + 1e-10, "relative energy bound")
        ok = pred == y
        for key in methods:
            row = q.loc[(tag, key)]
            base = b[key][:n]
            x = scores[key]
            require(x.shape == (n,) and np.isfinite(x).all(), key)
            alarm = np.empty(n, bool)
            for f in range(OPT["folds"]):
                j = fold == f
                alarm[j] = x[j] > lines.loc[(key, f), "threshold"]
                verification += 1
            require(
                (
                    row.n,
                    row.correct,
                    row.correct_fp,
                    row.before,
                    row.after,
                    row.both,
                    row.gained,
                    row.lost,
                    row.neither,
                )
                == (
                    n,
                    ok.sum(),
                    alarm[ok].sum(),
                    base.sum(),
                    alarm.sum(),
                    (base & alarm).sum(),
                    (~base & alarm).sum(),
                    (base & ~alarm).sum(),
                    (~base & ~alarm).sum(),
                ),
                (name, key, tag, "normal counts"),
            )
            close(
                [row.fpr_correct, row.before_rate, row.after_rate, row.delta],
                100
                * np.array(
                    [alarm[ok].mean(), base.mean(), alarm.mean(), alarm.mean() - base.mean()]
                ),
            )
            if tag == "normal":
                require(np.array_equal(base, alarm), key)
            elif key in [FIVE, "original"]:
                old = prior.loc[(tag, key)]
                close(
                    [row.after, row.correct, row.fpr_correct],
                    [old.n_alarm, n - old.wrong, old.alarm_right],
                )
            if tag == "shift1":
                v = shift.loc[key]
                close(
                    [row.after, row.gained, row.lost, row.fpr_correct],
                    [v.after, v.gained, v.lost, v.fpr_correct_after],
                )
    return dict(rows=len(q), fold_checks=verification, checks_against_prior=(len(tags) - 1) * 2)


def verify_shift(name, replay=None):
    c = read(name, "context")
    idx = layout(c)
    flag = read(name, "flags")
    shifted = read(name, "shift_flags")
    moved = read(name, "shift_scores")
    ctx = read(name, "shift_context")
    norm = csv("shift_normal", name).set_index("method")
    lines = csv("calibration", name).set_index(["method", "fold"])
    ref = pd.read_csv(REF / "calibration.csv", float_precision="round_trip")
    mc = (
        ref[(ref.model == name) & (ref.method == "maximum")]
        .sort_values("fold")
        .threshold.to_numpy()
    )
    flag["maximum"] = ctx["maximum_flag"]
    if replay is not None:
        replay.extend(prior_shift_protocol(name, c, idx, ctx, flag, shifted))
    old = idx["normal"]
    fold = c["fold"][: len(ctx["pred"])]
    require(np.array_equal(flag["maximum"], ctx["maximum"] > mc[fold]), "max cutoff replay")
    require(
        set(shifted) == set(CONTROL["shifted_methods"] + EXTRA["shift_controls"]), "shift coverage"
    )
    for k, b in shifted.items():
        cuts = lines.loc[k, "threshold"].sort_index().to_numpy() if k != "maximum" else mc
        require(np.array_equal(cuts, ctx["line_" + k]), "original cutoff")
        require(np.array_equal(moved[k] > cuts[fold], b), k)
        require(
            norm.loc[k, "before"] == flag[k][old].sum() and norm.loc[k, "after"] == b[old].sum(), k
        )
    q = csv("shift_paired", name).set_index(["method", "attack"])
    count = 0
    sample_info = read_json(DEST / name / "supplement" / "checks.json")
    require(len(sample_info["audit"]) == len(idx) * 2 - 1, "independent forwards")
    for role, meta in sample_info["audit"].items():
        require(sha(role_file(name, role)) == meta["source"], role)
    meta = read_json(DEST / name / "shift_audit.json")
    require(
        sha(HERE / "shift.py") == meta["code"]
        and sha(REF / "calibration.csv") == meta["original_calibration"],
        "shift identity",
    )
    for tag in TAGS:
        jj = idx[tag]
        i = c["ids"][jj]
        shift = bound_pack(role_file(name, "shift_" + tag))
        require(np.array_equal(shift["logits"].argmax(1), ctx["pred"][jj]), tag)
        keep = (
            c["success"][jj]
            & (ctx["pred"][i] == c["label"][i])
            & (ctx["pred"][jj] != c["label"][jj])
        )
        require(np.array_equal(ctx["strict"][jj], keep), tag)
        j = jj[keep]
        count += len(j)
        for k, b in shifted.items():
            r = q.loc[(k, tag)]
            a = flag[k][j]
            v = b[j]
            require(
                (r.n, r.before, r.after, r.gained, r.lost, r.both, r.neither)
                == (
                    len(j),
                    a.sum(),
                    v.sum(),
                    (~a & v).sum(),
                    (a & ~v).sum(),
                    (a & v).sum(),
                    (~a & ~v).sum(),
                ),
                (name, tag, k),
            )
            if len(j):
                close(
                    [r.before_rate, r.after_rate, r.delta],
                    100 * np.array([a.mean(), v.mean(), v.mean() - a.mean()]),
                )
    return dict(
        paired=int(count),
        rows=len(q),
        capture_checks=sum(r["rows"] for r in sample_info["audit"].values()),
    )


def check_tables():
    q = csv("metrics")
    hist = pd.read_csv(checked(REF / "metrics.csv"))
    extra = pd.read_csv(checked(REF / "external.csv"))
    old = pd.read_csv(checked(REF / "方位子空间版本复核.csv"))
    for src, dest, index in [
        (hist, q, ["model", "method", "attack"]),
        (old, q, ["model", "method", "attack"]),
        (extra, csv("external"), ["model", "method"]),
    ]:
        keys = src.select_dtypes("number").columns
        table = src.set_index(index)
        close(table[keys].to_numpy(), dest.set_index(index).loc[table.index, keys].to_numpy())
    require(len(q) == len(ITEMS) * len(MODELS) * len(TAGS), "grid length")
    for k in ["tpr", "auc", "tpr5", "tpr_all", "auc_all"]:
        grid = csv("matrix_" + k)
        for name in ["macro", *MODELS]:
            a = q if name == "macro" else q[q.model == name]
            b = grid[grid.model == name].set_index("method")
            require(b.display.notna().all(), "nonblank method labels")
            for panel, tags in dict(**GROUPS, **{t: [t] for t in TAGS}).items():
                means = a[a.attack.isin(tags)].groupby("method")[k].mean()
                close(means, b.loc[means.index, panel])
            for v in ["fpr", "fpr_wrong"]:
                rates = a[a.attack == TAGS[0]].groupby("method")[v].mean()
                close(b.loc[rates.index, v], rates)
    t = csv("transitions")
    require(
        (t.before == t.both + t.lost).all()
        and (t.after == t.both + t.gained).all()
        and (t.n == t.both + t.lost + t.gained + t.neither).all(),
        "transitions",
    )
    parts = csv("attribution")
    require(
        (parts.hits == parts[["late_only", "output_only", "both", "vote_only"]].sum(1)).all()
        and (parts.n == parts.hits + parts.miss).all(),
        "branch accounting",
    )
    data = csv("group").set_index(["method", "model", "scope"])
    ci = csv("bootstrap")
    for r in ci.itertuples():
        metric = {"normal": "fpr", "external": "external"}.get(r.metric, "tpr")
        scope = r.metric if metric == "tpr" else "all"
        close(r.point, data.loc[(r.method, r.model, scope), metric])
        close(r.delta, r.point - data.loc[(r.baseline, r.model, scope), metric])
    return dict(
        rows=len(q),
        reference=len(hist),
        version_check=len(old),
        external_check=len(extra),
        intervals=len(ci),
    )


def main(complete):
    checks = {k: verify_model(k) for k in MODELS}
    require(sum(c["success"] for c in checks.values()) == OPT["total_success"], "positive count")
    result = dict(models=checks, summary=check_tables())
    if complete:
        replay = []
        result["shift"] = {k: verify_shift(k, replay) for k in MODELS}
        result["shift_summary"] = check_paired_tables()
        result["shift_history"] = len(replay)
        pd.DataFrame(replay).to_csv(DEST / "shift_protocol.csv", encoding="utf-8-sig", index=False)
        result["normal"] = {k: verify_normal(k) for k in MODELS}
    json_write(DEST / ("verification.json" if complete else "main_checks.json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-only", action="store_true")
    with threadpool_limits(1):
        main(not parser.parse_args().main_only)
