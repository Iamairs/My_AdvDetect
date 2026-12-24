"""Independently reconstruct the post hoc detector and audit the paired tables."""

from math import ceil, floor

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from settings import (
    DEST,
    HERE,
    MODELS,
    OPT,
    TAGS,
    CENTERS,
    PLAN,
    PRIOR,
    bound_pack,
    ext_records,
    json_write,
    read_json,
    require,
    role_file,
    sha,
)
from reports_io import CONTROL, GROUPS, layout, read, selection
from relative_peak import BASES, CHANGED, ENERGY, FOCUS, METHOD, OUTPUTS, previous_maximum
from relative_analysis import METHODS, NAMES, STATS
from catalog import FIVE
from verify import close, csv

FILES = [*OUTPUTS, "relative_summary", "relative_repeat", "relative_cutoffs", "relative_stability"]


def assertions(row, **fields):
    for key, value in fields.items():
        try:
            close(row[key], value)
        except AssertionError as err:
            raise AssertionError((row.name, key, row[key], value)) from err


def pair(row, a, b):
    # Recompute the full two-by-two contingency table, including zero-sized panels.
    neither, gain, loss, both = np.bincount(2 * a.astype(int) + b, minlength=4)
    assertions(
        row,
        n=len(a),
        before=a.sum(),
        after=b.sum(),
        both=both,
        gained=gain,
        lost=loss,
        neither=neither,
    )
    if len(a):
        assertions(
            row,
            before_rate=100 * a.mean(),
            after_rate=100 * b.mean(),
            delta=100 * (gain - loss) / len(a),
        )
    else:
        require(pd.isna(row[["before_rate", "after_rate", "delta"]]).all(), "empty cell")


def auc_from_ranks(normal, positive):
    n = len(positive)
    ranks = rankdata(np.r_[positive, normal])[:n]
    return (ranks.sum() - n * (n + 1) / 2) / (len(normal) * n)


def recover_packet(name, role):
    path = DEST / name / "relative_peak" / (role + ".npz")
    info = read_json(path.with_suffix(".json"))
    require(info["model"] == name and info["role"] == role, role)
    require(info["checkpoint"] == PLAN["models"][name]["checkpoint"], name)
    for key, value in info["code"].items():
        require(sha(HERE / key if (HERE / key).exists() else PRIOR / key) == value, key)
    source = DEST / name / "normal" / path.name if role in CHANGED else role_file(name, role)
    require(info["source"] == sha(source), source)
    a, b = bound_pack(path), bound_pack(source)
    first, second = a["first"], a["second"]
    require(first.shape == second.shape == (info["n"], len(CENTERS)), "shape")
    require(np.all(first >= 0) and np.all(second >= 0), "energy sign")
    close(first[:, 0], b["first_late"], 1e-12)
    if role in CHANGED:
        close(second[:, 0], b["curvature_late"], 1e-12)
    else:
        close(second, b["energy_late"], 1e-12)
    # D1 = D2 + variance of the individual neighbors around their mean.
    variance = first - second
    require(variance.min() >= -1e-12, "four-neighbor variance")
    eps = OPT["curvature"]["floor"]
    scores = second / eps
    normal = first >= eps
    scores[normal] = 1 - variance[normal] / first[normal]
    require(scores.min() >= -1e-10 and scores.max() <= 1 + 1e-10, role)
    return scores, second


def check_model(name):
    base = DEST / name
    source = read_json(base / "relative_index.json")
    require(source["script"] == sha(HERE / "relative_peak.py"), "scoring version")
    require(source["config"] == sha(HERE / "relative_peak.yaml"), "config version")
    for file, digest in source["results"].items():
        require(sha(base / file) == digest, file)
    c, s = read(name, "context"), read(name, "shift_context")
    pos = layout(c)
    z = read(name, "relative_scores")
    cal = csv("relative_calibration", name).set_index("fold")
    previous = csv("calibration", name).set_index(["method", "fold"])
    clean, ext = pos["normal"], pos["external"]
    fold = c["fold"][clean]
    clean_predictions = c["label"][clean] == c["pred"][clean]
    a = np.empty_like(z["scores"])
    b = np.empty_like(z["moved"])
    locations = csv("relative_location", name).set_index("role")
    opposite = CENTERS.index(tuple(-v for v in OPT["shift"]))
    for role, j in pos.items():
        before, _ = recover_packet(name, role)
        a[j] = before.max(axis=1)
        if role == "external":
            continue
        after, _ = recover_packet(name, "shift_" + role)
        b[j] = after.max(axis=1)
        keep = np.ones(len(j), dtype=bool) if role == "normal" else s["strict"][j]
        old = before[keep]
        new = after[keep]
        original = old.argmax(axis=1) == 0
        restored = new.argmax(axis=1) == opposite
        row = locations.loc[role]
        assertions(
            row,
            n=len(old),
            initial_center_n=original.sum(),
            returned_n=restored.sum(),
            followed_n=(original & restored).sum(),
        )
        if len(old):
            assertions(
                row,
                old_center_mean=old[:, 0].mean(),
                new_center_mean=new[:, 0].mean(),
                old_peak_mean=old.max(1).mean(),
                new_peak_mean=new.max(1).mean(),
                new_reverse_mean=new[:, opposite].mean(),
                new_reverse_best=100 * restored.mean(),
                old_center_best=100 * original.mean(),
            )
    close(a, z["scores"], 1e-12)
    close(b, z["moved"], 1e-12)
    normal_cal = read(name, "calibration_scores", [f"cal_{i}" for i in range(OPT["folds"])])
    cuts = []
    for f in range(OPT["folds"]):
        ids = normal_cal[f"cal_{f}"]
        require(not np.intersect1d(c["scene"][ids], c["scene"][c["fold"] == f]).size, "scenes")
        k = ceil((len(ids) + 1) * (1 - OPT["fpr"])) - 1
        line = np.partition(a[ids], k)[k]
        assertions(cal.loc[f], cal=len(ids), threshold=line, evaluation=(fold == f).sum())
        cuts.append(line)
    limit = np.asarray(cuts)[c["fold"]]
    close(limit, z["thresholds"])
    alarm, moved = a > limit, b > limit[: len(b)]
    for key, val in [("alarm", alarm), ("alarms_shift", moved)]:
        require(np.array_equal(z[key], val), (name, key))
    group = csv("relative_metrics", name).set_index("attack")
    shifted = csv("relative_shift", name).set_index("attack")
    changes = csv("relative_changes", name).set_index(["role", "event", "reference"])
    baselines = read(name, "flags", [k for k in BASES if k != "maximum"])
    baselines["maximum"] = previous_maximum(name, c, pos, s)
    alternate = read(name, "shift_flags", BASES)
    for role, j in pos.items():
        ok = j if role in ("normal", "external") else j[c["success"][j]]
        for key in BASES:
            pair(changes.loc[(role, "main", key)], baselines[key][ok], alarm[ok])
        if role in ("normal", "external"):
            continue
        i = c["ids"][j]
        wrong = ~clean_predictions[i]
        line = np.sort(a[i])[::-1][floor(len(i) * OPT["fpr"])]
        alerts, tp = alarm[i], alarm[ok]
        five, other = baselines[FIVE][i], baselines[FIVE][ok]
        assertions(
            group.loc[role],
            n=len(i),
            pos=len(ok),
            tp=tp.sum(),
            fp=alerts.sum(),
            wrong=wrong.sum(),
            wrong_fp=alerts[wrong].sum(),
            tpr=100 * tp.mean(),
            fpr=100 * alerts.mean(),
            fpr_wrong=100 * alerts[wrong].mean(),
            tp_five_only=(other & ~tp).sum(),
            tp_method_only=(~other & tp).sum(),
            fp_five_only=(five & ~alerts).sum(),
            fp_method_only=(~five & alerts).sum(),
            tpr5=100 * (a[ok] > line).mean(),
            fpr5=100 * (a[i] > line).mean(),
            tpr_all=100 * alarm[j].mean(),
            auc=auc_from_ranks(a[i], a[ok]),
            auc_all=auc_from_ranks(a[i], a[j]),
        )
        eligible = s["pred"][c["ids"][ok]] == c["label"][ok]
        remains = s["pred"][ok] != c["label"][ok]
        keep = ok[eligible & remains]
        require(np.array_equal(keep, j[s["strict"][j]]), "paired IDs")
        assertions(
            shifted.loc[role],
            original=len(ok),
            clean_wrong=(~eligible).sum(),
            attack_correct=(eligible & ~remains).sum(),
        )
        pair(shifted.loc[role], alarm[keep], moved[keep])
        for k in BASES:
            pair(changes.loc[(role, "paired_before", k)], baselines[k][keep], alarm[keep])
            pair(changes.loc[(role, "paired_after", k)], alternate[k][keep], moved[keep])
    ext_row = csv("relative_external", name).iloc[0]
    ok = c["pred"][ext] == c["label"][ext]
    assertions(
        ext_row,
        n=len(ext),
        fp=alarm[ext].sum(),
        fpr=100 * alarm[ext].mean(),
        correct=ok.sum(),
        correct_fp=alarm[ext][ok].sum(),
        fpr_correct=100 * alarm[ext][ok].mean(),
    )
    vehicles = csv("relative_vehicles", name)
    keepers = pd.DataFrame(ext_records())
    require(
        vehicles.n.sum() == len(ext) and vehicles.fp.sum() == ext_row.fp, "extra vehicle totals"
    )
    for _, row in vehicles.iterrows():
        selected = (
            (keepers.label == row.vehicle)
            & (keepers.serial.astype(str) == str(row.serial))
            & (keepers.group == row.collection)
        ).to_numpy()
        same = alarm[ext][selected]
        assertions(
            row,
            n=len(same),
            fp=same.sum(),
            fpr=100 * same.mean(),
            correct=ok[selected].sum(),
            fp_correct=same[ok[selected]].sum(),
        )
    table = csv("relative_normal", name).set_index(["condition", "method"])
    for tag in ["normal", "shift1", *CHANGED]:
        role = "shift_normal" if tag == "shift1" else tag
        if tag in CHANGED:
            path = base / "normal" / (tag + ".npz")
            pred = bound_pack(path)["logits"].argmax(1)
        else:
            pred = (s if tag == "shift1" else c)["pred"][clean]
        ok = pred == c["label"][clean]
        score, energy = recover_packet(name, role)
        focus = energy.max(1) / energy.sum(1).clip(min=OPT["curvature"]["floor"])
        for key, v in [(METHOD, score.max(1)), (ENERGY, energy.max(1)), (FOCUS, focus)]:
            close(v, z[tag + "_" + key])
            if key == METHOD:
                start, line = alarm[clean], limit[clean]
            else:
                start = baselines[key][clean]
                line = previous.loc[key, "threshold"].sort_index().to_numpy()[fold]
            seen = v > line
            row = table.loc[(tag, key)]
            pair(row, start, seen)
            assertions(
                row, correct=ok.sum(), correct_fp=seen[ok].sum(), fpr_correct=100 * seen[ok].mean()
            )
    verify_splits(name, c, pos, z)
    result = dict(
        evaluation=len(a),
        right_shift=len(b),
        rows=len(group),
        normal=len(table),
        success=int(group.pos.sum()),
        strict=int(shifted.n.sum()),
        locations=len(locations),
        changes=len(changes),
        thresholds=len(cuts),
        vehicle_serials=len(vehicles),
        packets=len(pos) * 2 - 1 + len(CHANGED),
    )
    print(name, result, flush=True)
    return result


def verify_splits(name, c, pos, z):
    """Repeat thresholds from per-scene assignments, independently of split_ids and orbit.score."""
    clean = pos["normal"]
    scenes = np.unique(c["scene"][clean])
    cut = csv("relative_cutoffs", name).set_index(["method", "seed", "fold"])
    rep = csv("relative_repeat", name).set_index(["method", "seed"])
    sh = read(name, "shift_context", ["strict"])["strict"]
    start = STATS["repeat_seed"]
    for seed in range(start, start + STATS["repeat_splits"]):
        parts = np.array_split(np.random.default_rng(seed).permutation(scenes), OPT["folds"])
        lines, assignment = [], np.full(len(c["scene"]), -1)
        for f in range(OPT["folds"]):
            assignment[np.isin(c["scene"], parts[f])] = f
            cal = clean[np.isin(c["scene"][clean], parts[(f + 1) % OPT["folds"]])]
            line = np.sort(z["scores"][cal])[ceil((len(cal) + 1) * (1 - OPT["fpr"])) - 1]
            assertions(cut.loc[(METHOD, seed, f)], n=len(cal), threshold=line)
            lines.append(line)
        require(assignment.min() >= 0, "unassigned")
        limit = np.asarray(lines)[assignment]
        flags, after = z["scores"] > limit, z["moved"] > limit[: len(z["moved"])]
        vals = dict(
            normal=100 * flags[clean].mean(),
            shift1=100 * after[clean].mean(),
            external=100 * flags[pos["external"]].mean(),
        )
        for g, tags in GROUPS.items():
            jj = [pos[t] for t in tags]
            vals[g] = np.mean([100 * flags[j][c["success"][j]].mean() for j in jj])
            if "after_" + g in NAMES:
                vals["before_" + g] = np.mean([100 * flags[j][sh[j]].mean() for j in jj])
                vals["after_" + g] = np.mean([100 * after[j][sh[j]].mean() for j in jj])
        assertions(rep.loc[(METHOD, seed)], **vals)


def check_tables(names):
    for key in OUTPUTS:
        full = csv(key)
        require(set(full.model) == set(names), "model coverage")
        for name in names:
            pd.testing.assert_frame_equal(
                full[full.model == name].reset_index(drop=True),
                csv(key, name),
                check_dtype=False,
                rtol=0,
                atol=1e-10,
            )
    table = csv("relative_summary").set_index(["model", "method", "scope"]).sort_index()
    comparisons = csv("relative_stability")
    repeats = csv("relative_repeat")
    prior = csv("bootstrap").set_index(["model", "method", "metric", "baseline"])
    rates = [read(name, "relative_draws", ["rates"])["rates"] for name in names]
    reference = csv("group").set_index(["model", "method", "scope"])
    previous = csv("shift_summary").set_index(["model", "method", "attack"])
    require(len(comparisons) == (len(names) + 1) * len(NAMES) * len(BASES), "interval coverage")
    require(
        len(table) == (len(names) + 1) * (len(GROUPS) + len(TAGS)) * len(METHODS),
        "summary coverage",
    )
    for model, values in zip([*names, "macro"], [*rates, np.mean(rates, axis=0)], strict=True):
        can_use_prior = model != "macro" or set(names) == set(MODELS)
        for method in METHODS:
            rows = table.loc[(model, method)]
            for scope, tags in GROUPS.items():
                selects = rows.loc[tags]
                row = rows.loc[scope]
                for col in ["pos", "tp", "n", "before", "after", "lost", "gained"]:
                    close(row[col], selects[col].sum())
                for col in [
                    "tpr",
                    "auc",
                    "tpr5",
                    "fpr",
                    "wrong",
                    "external",
                    "before_rate",
                    "after_rate",
                    "delta",
                ]:
                    close(row[col], np.mean(selects[col].to_numpy()))
                if model == "macro":
                    check = table.loc[[(k, method, scope) for k in names]]
                    for col in [
                        "tpr",
                        "auc",
                        "tpr5",
                        "fpr",
                        "wrong",
                        "external",
                        "before_rate",
                        "after_rate",
                    ]:
                        close(row[col], np.mean(check[col].to_numpy()))
                    require(row.n == check.n.sum() and row.pos == check.pos.sum(), "pooled counts")
                if method != METHOD and can_use_prior:
                    ref = reference.loc[(model, method, scope)]
                    assertions(row, tpr=ref.tpr, external=ref.external, auc=ref.auc, fpr=ref.fpr)
                    if scope != "six":
                        old = previous.loc[(model, method, scope)]
                        assertions(
                            row, n=old.n, before=old.before, after=old.after, delta=old.delta
                        )
        rep = repeats if model == "macro" else repeats[repeats.model == model]
        for j, metric in enumerate(NAMES):
            block = comparisons[(comparisons.metric == metric) & (comparisons.model == model)]
            by_seed = rep.groupby(["method", "seed"])[metric].mean()
            for _, row in block.iterrows():
                right = METHODS.index(row.baseline)
                gap = values[j, :, 0] - values[j, :, right]
                low, high = np.percentile(gap[1:], 100 * np.array(CONTROL["confidence"]))
                diff = by_seed.loc[METHOD] - by_seed.loc[row.baseline]
                assertions(
                    row,
                    point=values[j, 0, 0],
                    reference=values[j, 0, right],
                    low=low,
                    high=high,
                    delta=gap[0],
                    draws=STATS["scene_draws"],
                    repeats=len(diff),
                    mean=by_seed.loc[METHOD].mean(),
                    repeat_delta=diff.mean(),
                    minimum=diff.min(),
                    maximum=diff.max(),
                )
                if (
                    can_use_prior
                    and row.baseline
                    in (
                        "curvature_late",
                        "relative_late",
                        ENERGY,
                        FOCUS,
                    )
                    and metric in [*GROUPS, "normal", "external"]
                ):
                    earlier = prior.loc[(model, row.baseline, metric, FIVE)]
                    d = values[j, 1:, right] - values[j, 1:, METHODS.index(FIVE)]
                    close(
                        np.percentile(d, 100 * np.array(CONTROL["confidence"])),
                        [earlier.low, earlier.high],
                    )
    return dict(rows=len(table), intervals=len(comparisons), repeats=len(repeats))


if __name__ == "__main__":
    with threadpool_limits(1):
        names = selection()
        require(read_json(DEST / "relative_audit.json")["models"] == names, "audit coverage")
        checks = {name: check_model(name) for name in names}
        if set(names) == set(MODELS):
            require(sum(r["success"] for r in checks.values()) == OPT["total_success"], "coverage")
        summary = check_tables(names)
        print(summary)
        json_write(
            DEST / "relative_verification.json",
            dict(
                models=checks,
                summary=summary,
                tables={k: sha(DEST / (k + ".csv")) for k in FILES},
                files={
                    k: sha(HERE / k)
                    for k in [
                        "relative_peak.py",
                        "extract_relative.py",
                        "relative_analysis.py",
                        "relative_peak.yaml",
                        "relative_analysis.yaml",
                        "verify_relative.py",
                    ]
                },
            ),
        )
