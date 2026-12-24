"""A single post hoc check. Compare the same deep-layer ratio at five centers.

All tables and scores have separate filenames. Earlier decisions are read-only.
"""

from math import ceil
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from settings import (
    HERE,
    DEST,
    MODELS,
    OUT,
    PLAN,
    TAGS,
    OPT,
    PRIOR,
    CENTERS,
    read_json,
    require,
    sha,
    bound_pack,
    role_file,
    ext_records,
    json_write,
)
from reports_io import check_run, layout, paired, read, selection, percentage, save, GROUPS
from estimator_comparison import measure
from common import threshold
from catalog import FIVE
from orbit import score as orbit_score

CONFIG = HERE / "relative_peak.yaml"
RULE = yaml.safe_load(CONFIG.read_text("utf8"))
METHOD = RULE["method"]
BASES = RULE["comparisons"]
CHANGED = yaml.safe_load((HERE / "normal_checks.yaml").read_text("utf8"))["conditions"]
CENTER = "relative_late"
ENERGY = "curvature_peak"
FOCUS = "curvature_focus"
OUTPUTS = [
    "relative_metrics",
    "relative_shift",
    "relative_normal",
    "relative_external",
    "relative_location",
    "relative_calibration",
    "relative_vehicles",
    "relative_changes",
]


def ratio(first, second):
    require(
        first.shape == second.shape and first.ndim == 2 and first.shape[1] == 5, "location matrices"
    )
    require(np.all(np.isfinite(first)) and np.all(np.isfinite(second)), "nonfinite")
    require(
        np.all((second >= 0) & (first >= 0)) and np.all(second <= first + 1e-12), "energy bound"
    )
    value = second / np.maximum(first, OPT["curvature"]["floor"])
    require(np.max(value) <= 1 + 1e-10, "ratio exceeds one")
    return value


def calibrate(normal, fold):
    """No fit for a single score. Calibrate on an untouched normal fold per evaluation fold."""
    require(
        normal.shape == fold.shape
        and normal.ndim == 1
        and np.all(np.isfinite(normal))
        and np.array_equal(np.unique(fold), np.arange(OPT["folds"])),
        "normal calibration",
    )
    lines = []
    sizes = []
    for f in range(OPT["folds"]):
        x = normal[fold == (f + 1) % OPT["folds"]]
        line = threshold(x)
        rank = ceil((len(x) + 1) * (1 - OPT["fpr"]))
        require(np.sort(x)[rank - 1] == line, "threshold")
        lines.append(line)
        sizes.append(len(x))
    return np.asarray(lines), sizes


def packet(name, role):
    f = DEST / name / "relative_peak" / (role + ".npz")
    header = read_json(f.with_suffix(".json"))
    p = (DEST / name / "normal" / f.name) if role in CHANGED else role_file(name, role)
    require(header["source"] == sha(p) and header["model"] == name and header["role"] == role, role)
    require(header["checkpoint"] == PLAN["models"][name]["checkpoint"], name)
    for key, digest in header["code"].items():
        source = HERE / key if (HERE / key).exists() else PRIOR / key
        require(sha(source) == digest, key)
    z = bound_pack(f)
    require(len(z["first"]) == header["n"], "row count")
    r = ratio(z["first"], z["second"])
    previous = bound_pack(p)
    ref = previous["first_late"]
    np.testing.assert_allclose(ref, z["first"][:, 0], rtol=1e-10, atol=1e-12)
    if role in CHANGED:
        np.testing.assert_allclose(
            previous["curvature_late"], z["second"][:, 0], rtol=1e-10, atol=1e-12
        )
    else:
        np.testing.assert_allclose(previous["energy_late"], z["second"], rtol=1e-10, atol=1e-12)
    return r, z["first"], z["second"]


def summary_location(name, tag, before, after, who, reference, cut):
    # The opposite neighbor is defined by the translation, never by a label or score.
    reverse = CENTERS.index(tuple(-v for v in OPT["shift"]))
    row = dict(model=name, role=tag, n=int(who.sum()))
    initial = before[0][who].argmax(1) == 0
    returned = after[0][who].argmax(1) == reverse
    row.update(
        initial_center_n=initial.sum(),
        returned_n=returned.sum(),
        followed_n=(initial & returned).sum(),
        followed=percentage(returned[initial]),
    )
    for phase, values in [("old", before), ("new", after)]:
        r, first, second = (v[who] for v in values)
        relative = r[:, 0]
        high = r.max(1)
        best = r.argmax(1)
        line = reference[who]
        new_line = cut[who]
        if not len(r):
            continue
        sub = dict(
            center_mean=float(relative.mean()),
            peak_mean=float(high.mean()),
            first_median=float(np.median(first[:, 0])),
            second_median=float(np.median(second[:, 0])),
            first_mean=first[:, 0].mean(),
            second_mean=second[:, 0].mean(),
            center_median=float(np.median(relative)),
            peak_median=float(np.median(high)),
            center_rate=percentage(relative > line),
            peak_rate=percentage(high > new_line),
            center_best=percentage(best == 0),
            reverse_best=percentage(best == reverse),
            reverse_mean=r[:, reverse].mean(),
            center_line_mean=line.mean(),
            peak_line_mean=new_line.mean(),
            tie_best=percentage((r == high[:, None]).sum(1) > 1),
        )
        row.update({phase + "_" + k: v for k, v in sub.items()})
    return row


def previous_maximum(name, c, idx, after):
    """Extend the original thirteen-view decision vector to the unshifted extra vehicles."""
    x = idx["external"]
    require(np.array_equal(x, np.arange(len(after["strict"]), len(c["fold"]))), "external order")
    original = bound_pack(OUT / "orbit" / name / "external.npz")
    require(np.array_equal(original["original"], c["pred"][x]), "external predictions")
    prior = read_json(DEST / name / "shift_audit.json")["maximum_scale"]
    alert = np.empty(len(x), dtype=bool)
    for f, scales in enumerate(prior):
        part = np.flatnonzero(c["fold"][x] == f)
        value = orbit_score(original, part, scales, ["maximum"])["maximum"]
        alert[part] = value > after["line_maximum"][f]
    check = read_selected("external")
    row = check[(check.model == name) & (check.method == "maximum")].squeeze()
    require(len(alert) == row.n and alert.sum() == row.fp, "archived maximum")
    return np.r_[after["maximum_flag"], alert]


def run(name):
    check_run(name)
    c = read(name, "context")
    idx = layout(c)
    after = read(name, "shift_context")
    base = read(name, "flags", [k for k in BASES if k != "maximum"])
    shifted = read(name, "shift_flags", BASES)
    z0 = read(name, "scores", [CENTER, ENERGY, FOCUS])
    z1 = read(name, "shift_scores", [CENTER, ENERGY, FOCUS])
    old_cuts = pd.read_csv(DEST / name / "calibration.csv", float_precision="round_trip")
    old_cuts = old_cuts.set_index(["method", "fold"])
    norm = idx["normal"]
    fold = c["fold"][norm]
    old = packet(name, "normal")
    normal = old[0].max(1)
    lines, sizes = calibrate(normal, fold)
    center_lines = old_cuts.loc[CENTER, "threshold"].sort_index().to_numpy()
    calrows = []
    for f, line in enumerate(lines):
        calrows.append(
            dict(
                model=name,
                method=METHOD,
                fold=f,
                cal=sizes[f],
                threshold=line,
                original=center_lines[f],
                evaluation=int((fold == f).sum()),
            )
        )
    thresholds = lines[c["fold"]]
    scores = np.full(len(c["role"]), np.nan)
    moved = np.full(len(after["pred"]), np.nan)
    changes = []
    normals = []
    detail = []
    shifts = []
    locations = []
    vehicles = []
    strict = after["strict"]
    require(
        np.array_equal(np.flatnonzero(c["role"] != "external"), np.arange(len(moved)))
        and np.array_equal(norm, np.arange(OPT["normal_n"])),
        "paired block layout",
    )
    base["maximum"] = previous_maximum(name, c, idx, after)
    for tag in ["normal", *TAGS, "external"]:
        j = idx[tag]
        observed = old if tag == "normal" else packet(name, tag)
        r, _, e = observed
        scores[j] = r.max(1)
        for spec, z in [
            (CENTER, r[:, 0]),
            (ENERGY, e.max(1)),
            (FOCUS, e.max(1) / np.maximum(e.sum(1), OPT["curvature"]["floor"])),
        ]:
            np.testing.assert_allclose(z, z0[spec][j], rtol=1e-10, atol=1e-12)
        if tag == "external":
            continue
        transformed = packet(name, "shift_" + tag)
        r, _, e = transformed
        moved[j] = r.max(1)
        for spec, z in [
            (CENTER, r[:, 0]),
            (ENERGY, e.max(1)),
            (FOCUS, e.max(1) / np.maximum(e.sum(1), OPT["curvature"]["floor"])),
        ]:
            np.testing.assert_allclose(z, z1[spec][j], rtol=1e-10, atol=1e-12)
        valid = np.ones(len(j), bool) if tag == "normal" else strict[j]
        loc = summary_location(
            name, tag, observed, transformed, valid, center_lines[c["fold"][j]], thresholds[j]
        )
        locations.append(loc)
    require(np.isfinite(scores).all() and np.isfinite(moved).all(), "role coverage")
    alarm = scores > thresholds
    alarms_shift = moved > thresholds[: len(moved)]
    changes_map = {"normal": norm, "external": idx["external"]}
    for tag in TAGS:
        j = idx[tag]
        i = c["ids"][j]
        mask = c["success"][j]
        wrong = c["pred"][i] != c["label"][i]
        success = j[mask]
        row = measure(
            name,
            tag,
            METHOD,
            scores[i],
            scores[j],
            alarm[i],
            alarm[j],
            mask,
            wrong,
            base[FIVE][success],
            base[FIVE][i],
        )
        u = roc_auc_score(
            np.r_[np.zeros(len(i)), np.ones(len(success))], np.r_[scores[i], scores[success]]
        )
        np.testing.assert_allclose(row["auc"], u, rtol=0, atol=1e-12)
        detail.append(row)
        hold = j[strict[j]]
        good = after["pred"][i] == c["label"][i]
        wrong_shift = after["pred"][j] != c["label"][j]
        require(np.array_equal(strict[j], mask & good & wrong_shift), tag)
        shifts.append(
            dict(
                model=name,
                attack=tag,
                method=METHOD,
                original=int(mask.sum()),
                clean_wrong=(mask & ~good).sum(),
                attack_correct=(mask & good & ~wrong_shift).sum(),
                **paired(alarm[hold], alarms_shift[hold]),
            )
        )
        changes_map[tag] = success
        for other in BASES:
            for event, v, w in [
                ("paired_before", base[other][hold], alarm[hold]),
                ("paired_after", shifted[other][hold], alarms_shift[hold]),
            ]:
                changes.append(
                    dict(model=name, role=tag, reference=other, event=event, **paired(v, w))
                )
    for role, j in changes_map.items():
        for other in BASES:
            changes.append(
                dict(
                    model=name,
                    role=role,
                    reference=other,
                    event="main",
                    **paired(base[other][j], alarm[j]),
                )
            )
    x = idx["external"]
    correct = c["pred"][x] == c["label"][x]
    external = [
        dict(
            model=name,
            method=METHOD,
            n=len(x),
            fp=alarm[x].sum(),
            fpr=percentage(alarm[x]),
            correct=correct.sum(),
            correct_fp=alarm[x][correct].sum(),
            fpr_correct=percentage(alarm[x][correct]),
        )
    ]
    for (label, serial, group), q in pd.DataFrame(ext_records()).groupby(
        ["label", "serial", "group"]
    ):
        j = x[q.index]
        ok = c["pred"][j] == c["label"][j]
        vehicles.append(
            dict(
                model=name,
                method=METHOD,
                vehicle=label,
                serial=serial,
                collection=group,
                n=len(j),
                fp=alarm[j].sum(),
                fpr=percentage(alarm[j]),
                correct=ok.sum(),
                fp_correct=alarm[j][ok].sum(),
                fpr_correct=percentage(alarm[j][ok]),
            )
        )
    changescores = {}
    # Five-center energy baselines are included here for their ordinary transformations too.
    base_norm = {METHOD: alarm[norm], ENERGY: base[ENERGY][norm], FOCUS: base[FOCUS][norm]}
    for tag in ["normal", "shift1", *CHANGED]:
        if tag == "normal":
            values = {METHOD: normal, ENERGY: z0[ENERGY][norm], FOCUS: z0[FOCUS][norm]}
            pred = c["pred"][norm]
        elif tag == "shift1":
            values = {METHOD: moved[norm], ENERGY: z1[ENERGY][norm], FOCUS: z1[FOCUS][norm]}
            pred = after["pred"][norm]
        else:
            r, _, e = packet(name, tag)
            values = {
                METHOD: r.max(1),
                ENERGY: e.max(1),
                FOCUS: e.max(1) / np.maximum(e.sum(1), OPT["curvature"]["floor"]),
            }
            pred = bound_pack(DEST / name / "normal" / (tag + ".npz"))["logits"].argmax(1)
        ok = pred == c["label"][norm]
        for k, v in values.items():
            limit = lines if k == METHOD else old_cuts.loc[k, "threshold"].sort_index().to_numpy()
            flag = v > limit[fold]
            if tag == "normal":
                require(np.array_equal(flag, base_norm[k]), (name, k, "unshifted"))
            if tag == "shift1":
                ref_flag = alarms_shift if k == METHOD else shifted[k]
                require(np.array_equal(flag, ref_flag[norm]), (name, k, "shift"))
            normals.append(
                dict(
                    model=name,
                    method=k,
                    condition=tag,
                    correct=ok.sum(),
                    correct_fp=flag[ok].sum(),
                    fpr_correct=percentage(flag[ok]),
                    **paired(base_norm[k], flag),
                )
            )
            changescores[tag + "_" + k] = v
    for filename, rows in zip(
        OUTPUTS,
        [detail, shifts, normals, external, locations, calrows, vehicles, changes],
        strict=True,
    ):
        save(rows, filename, model=name)
    np.savez(
        DEST / name / "relative_scores.npz",
        scores=scores,
        alarm=alarm,
        moved=moved,
        alarms_shift=alarms_shift,
        thresholds=thresholds,
        **changescores,
    )
    print(
        name,
        "main",
        round(pd.DataFrame(detail).tpr.mean(), 3),
        "external",
        round(external[0]["fpr"], 3),
        "paired 4",
        pd.DataFrame(shifts).iloc[:3][["before_rate", "after_rate"]].mean().round(3).to_list(),
        flush=True,
    )


def read_selected(label):
    a = pd.read_csv(DEST / (label + ".csv"), encoding="utf-8-sig")
    return a[a.method.isin(BASES)]


def combined(full, shift, external, names=MODELS):
    for data in [full, shift]:
        require(set(data.model) == set(names), "paired model coverage")
        require(not data.duplicated(["model", "method", "attack"]).any(), "duplicate panel")
    require(not external.duplicated(["model", "method"]).any(), "duplicate external data")
    require(full.groupby(["model", "attack"]).pos.nunique().eq(1).all(), "main denominator")
    require(shift.groupby(["model", "attack"]).n.nunique().eq(1).all(), "paired denominator")
    rows = []
    for model in ["macro", *names]:

        def restrict(x):
            return x if model == "macro" else x[x.model == model]

        a = restrict(full)
        b = restrict(shift)
        ext = restrict(external)
        for key in [METHOD, *BASES]:
            u = a[a.method == key]
            v = b[b.method == key]
            e = ext[ext.method == key]
            unit = 1 if model != "macro" else len(names)
            require(len(u) == len(v) == len(TAGS) * unit and len(e) == unit, (key, model))
            for scope, subset in {**GROUPS, **{k: [k] for k in TAGS}}.items():
                g = u[u.attack.isin(subset)]
                q = v[v.attack.isin(subset)]
                regular = u[u.attack == TAGS[0]]
                all_ok = (q.n > 0).all()
                rows.append(
                    dict(
                        model=model,
                        method=key,
                        scope=scope,
                        valid=(q.n > 0).sum(),
                        cells=len(q),
                        pos=g.pos.sum(),
                        tp=g.tp.sum(),
                        tpr=g.tpr.mean(),
                        auc=g.auc.mean(),
                        tpr5=g.tpr5.mean(),
                        fpr=regular.fpr.mean(),
                        wrong=regular.fpr_wrong.mean(),
                        external=e.fpr.mean(),
                        n=q.n.sum(),
                        before=q.before.sum(),
                        after=q.after.sum(),
                        before_rate=q.before_rate.mean() if all_ok else np.nan,
                        after_rate=q.after_rate.mean() if all_ok else np.nan,
                        delta=q.delta.mean() if all_ok else np.nan,
                        gained=q.gained.sum(),
                        lost=q.lost.sum(),
                    )
                )
    return pd.DataFrame(rows)


def selected_rows(label, names):
    return pd.concat(
        [
            pd.read_csv(DEST / name / (label + ".csv"), encoding="utf-8-sig").assign(model=name)
            for name in names
        ],
        ignore_index=True,
    )


def aggregate(names):
    # An incomplete addendum must not silently use four-model benchmarks.
    require(len(set(names)) == len(names) and set(names) <= set(MODELS), "model selection")
    for name in names:
        paths = [DEST / name / (label + ".csv") for label in OUTPUTS]
        scores = DEST / name / "relative_scores.npz"
        saved = read_json(DEST / name / "relative_index.json")
        require(saved["script"] == sha(HERE / "relative_peak.py"), (name, "mixed versions"))
        require(saved["config"] == sha(CONFIG), (name, "mixed configuration"))
        for path in [*paths, scores]:
            require(sha(path) == saved["results"][path.name], (name, path.name))
    tables = {k: save(selected_rows(k, names), k) for k in OUTPUTS}

    def add_reference(original, new):
        source = read_selected(original)
        return pd.concat([source[source.model.isin(names)], tables[new]], ignore_index=True)

    full = add_reference("metrics", "relative_metrics")
    shift = add_reference("shift_paired", "relative_shift")
    external = add_reference("external", "relative_external")
    q = save(combined(full, shift, external, names), "relative_summary")
    view = q[(q.model == "macro") & q.scope.isin(["all", "four", "eight", "l2"])]
    print(
        view[["method", "scope", "tpr", "fpr", "external", "n", "before_rate", "after_rate"]]
        .round(3)
        .to_string(index=False)
    )
    audit = {}
    for name in names:
        base = DEST / name
        audit[name] = {
            f.name: sha(f)
            for f in [
                base / "relative_scores.npz",
                base / "relative_index.json",
                base / "calibration.csv",
                base / "shift_context.npz",
                *sorted((base / "relative_peak").glob("*.json")),
            ]
        }
    json_write(
        DEST / "relative_audit.json",
        dict(models=names, inputs=audit, config=sha(CONFIG), script=sha(HERE / "relative_peak.py")),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        requested = selection()
        for name in requested:
            run(name)
            json_write(
                DEST / name / "relative_index.json",
                dict(
                    config=sha(CONFIG),
                    script=sha(HERE / "relative_peak.py"),
                    results={
                        f: sha(DEST / name / f)
                        for f in ["relative_scores.npz", *[s + ".csv" for s in OUTPUTS]]
                    },
                ),
            )
        aggregate(requested)
