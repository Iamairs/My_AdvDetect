"""对同一批仍有效的样本，保持原拟合参数和阈值不变，比较整体右移前后。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from settings import (
    DEST,
    HERE,
    MODELS,
    OPT,
    OUT,
    P,
    REF,
    TAGS,
    bound_pack,
    json_write,
    read_json,
    require,
    role_file,
    sha,
)
from catalog import FIVE
from observations import collect
from run_scores import build_scores, five_raw
from reports_io import CONTROL, EXTRA, check_run, joined, save, paired, percentage, read, selection
from orbit import scale, score

PRIMARY = CONTROL["shifted_methods"]
CONTROLS = EXTRA["shift_controls"]
METHODS = PRIMARY + CONTROLS


def additional_orbit(name, tag):
    if tag in P["secondary"]:
        path = DEST / name / "supplement" / (tag + ".npz")
        meta = read_json(path.with_suffix(".json"))
        require(meta["role"] == "shift_" + tag and meta["model"] == name, "supplement")
        require(meta["source"] == sha(role_file(name, "shift_" + tag)), tag)
        require(meta["code"]["supplement.py"] == sha(HERE / "supplement.py"), "supplement code")
    else:
        key = "shift1" if tag == "normal" else "reflect_shift_" + tag
        path = OUT / "orbit" / name / (key + ".npz")
    return bound_pack(path)


def prior_controls(name, source, table, original):
    """Apply the historical projected-feature rules at exactly the old fit and cutoff."""
    fold = source["context"]["fold"]
    n = len(fold)
    roles = source["roles"]
    params = pd.read_csv(REF / "calibration.csv", float_precision="round_trip")
    params = params[params.model == name].set_index(["method", "fold"])
    normal = bound_pack(OUT / "orbit" / name / "normal.npz")
    scales = []
    for f in range(OPT["folds"]):
        train = source["parts"][(f + 2) % 3]
        # 'maximum' in r041 uses the 13-position implementation's original response scales.
        # Reconstruct them from the same unshifted normal pack. No shifted input enters a fit.
        scales.append(scale(normal, train, OPT["curvature"]["normal_quantile"]))
        table.loc[("maximum", f), "threshold"] = params.loc[("maximum", f), "threshold"]
        require(table.loc[(FIVE, f), "threshold"] == params.loc[(FIVE, f), "threshold"], (name, f))
    results = {k: np.empty(n) for k in CONTROLS}
    zbefore = np.empty(n)
    for tag, j in roles.items():
        new = additional_orbit(name, tag)
        old = bound_pack(OUT / "orbit" / name / (tag + ".npz"))
        require(np.array_equal(new["original"], source["context"]["pred"][j]), tag)
        require(np.array_equal(new["flips"][:, 0], source["raw"]["vote"][j]), tag)
        for f, levels in enumerate(scales):
            rows = np.flatnonzero(fold[j] == f)
            part = params.loc[(FIVE, f)]
            peak = np.maximum(
                new["deep"][rows, 0] / part.view_late, new["output"][rows, 0] / part.centered
            )
            results[FIVE][j][rows] = new["flips"][rows, 0].astype(float) + peak / (1 + peak)
            for packet, dest in [(old, zbefore), (new, results["maximum"])]:
                dest[j][rows] = score(packet, rows, levels, ["maximum"])["maximum"]
    original["maximum"] = zbefore > table.loc["maximum", "threshold"].sort_index().to_numpy()[fold]
    metrics = pd.read_csv(REF / "metrics.csv")
    for row in metrics[(metrics.model == name) & (metrics.method == "maximum")].itertuples():
        j = roles[row.attack]
        flag = original["maximum"]
        require(
            flag[j][source["context"]["success"][j]].sum() == row.tp
            and flag[source["context"]["ids"][j]].sum() == row.fp,
            "unshifted maximum replay",
        )
    return results, zbefore, scales


def shifted_values(name, source, old_flags):
    fixed, fits, _, _ = build_scores(name, source, True)
    fold = source["context"]["fold"]
    params = read(name, "parameters")
    result = {k: fixed[k] for k in PRIMARY if k in fixed}
    result["raw"] = np.empty(len(fold))
    result["rel_ridge"] = np.empty(len(fold))
    for f in range(OPT["folds"]):
        i = fold == f
        coef = params[f"fold{f}_rel_ridge_coef"]
        intercept = params[f"fold{f}_rel_ridge_intercept"]
        pred = fits.shallow[i] @ coef.T + intercept
        result["rel_ridge"][i] = np.square(fits.deep[i] - pred).mean(1)
        result["raw"][i] = five_raw(fixed, scale=params[f"scale{f}"])[i]
    table = pd.read_csv(DEST / name / "calibration.csv", float_precision="round_trip").set_index(
        ["method", "fold"]
    )
    prior, maximum, scales = prior_controls(name, source, table, old_flags)
    result.update(prior)
    require(set(result) == set(METHODS), "shifted detectors")
    lines = {k: table.loc[k, "threshold"].sort_index().to_numpy() for k in METHODS}
    require(all(np.isfinite(v).all() for v in [*result.values(), *lines.values()]), "finite values")
    flags = {k: z > lines[k][fold] for k, z in result.items()}
    return result, flags, lines, maximum, scales


def pair_mask(success, correct_shift, wrong_shift):
    """Partition original success unambiguously, even when both conditions fail."""
    return (
        success & correct_shift & wrong_shift,
        success & ~correct_shift,
        success & correct_shift & ~wrong_shift,
    )


def compare(name, source, before, after):
    c = source["context"]
    p, y = c["pred"], c["label"]
    roles = source["roles"]
    clean = roles["normal"]
    ok = p[clean] == y[clean]
    normal, pairs, peaks = [], [], []
    for key in METHODS:
        a, b = before[key][clean], after[key][clean]
        normal.append(
            dict(
                model=name,
                method=key,
                **paired(a, b),
                correct_before=int(np.sum(c["archived_pred"][clean] == y[clean])),
                correct_after=int(ok.sum()),
                fpr_correct_after=percentage(b[ok]),
            )
        )
    strict = np.zeros(len(y), bool)
    for tag in TAGS:
        j = roles[tag]
        i = c["ids"][j]
        success = c["success"][j]
        mask, miss1, miss2 = pair_mask(success, ok[i], p[j] != y[j])
        require(mask.sum() + miss1.sum() + miss2.sum() == success.sum(), tag)
        strict[j] = mask
        for key in METHODS:
            a, b = before[key][j][mask], after[key][j][mask]
            pairs.append(
                dict(
                    model=name,
                    attack=tag,
                    method=key,
                    original=int(success.sum()),
                    clean_wrong=int(miss1.sum()),
                    attack_correct=int(miss2.sum()),
                    **paired(a, b),
                )
            )
        old = bound_pack(role_file(name, tag))
        for level in ("late", "logits"):
            key = "energy_" + level
            peak_before = old[key][mask].argmax(1)
            peak_after = source["raw"][key][j][mask].argmax(1)
            # Content shifted right. The left-shifted neighbor approximately restores its old location.
            restore = OPT["centers"].index([-v for v in OPT["shift"]])
            peaks.append(
                dict(
                    model=name,
                    attack=tag,
                    level=level,
                    n=int(mask.sum()),
                    initial_center=percentage(peak_before == 0),
                    shifted_center=percentage(peak_after == 0),
                    opposite=percentage(peak_after == restore),
                    follows=percentage(peak_after[peak_before == 0] == restore),
                    initial_center_n=int((peak_before == 0).sum()),
                )
            )
    return pd.DataFrame(pairs), pd.DataFrame(normal), pd.DataFrame(peaks), strict


def run(name):
    check_run(name)
    source = collect(name, True)
    c = source["context"]
    old = read(name, "context")
    for k in ["ids", "scene", "label", "archived_pred", "success", "fold", "role", "az"]:
        require(np.array_equal(c[k], old[k][: len(c[k])]), (name, k))
    before = read(name, "flags", [*PRIMARY, FIVE])
    z, after, lines, maximum, scales = shifted_values(name, source, before)
    pairs, normal, peaks, strict = compare(name, source, before, after)
    folder = DEST / name
    save(pairs, "shift_paired", model=name)
    save(normal, "shift_normal", model=name)
    save(peaks, "shift_peaks", model=name)
    np.savez(folder / "shift_scores.npz", **z)
    np.savez(folder / "shift_flags.npz", **after)
    np.savez(
        folder / "shift_context.npz",
        pred=c["pred"],
        strict=strict,
        maximum=maximum,
        maximum_flag=before["maximum"],
        **{"line_" + k: v for k, v in lines.items()},
    )
    json_write(
        folder / "shift_audit.json",
        dict(
            inputs=source["audit"],
            code=sha(HERE / "shift.py"),
            original_calibration=sha(REF / "calibration.csv"),
            maximum_scale=[
                {k: float(v) for k, v in r.items() if k in ["deep", "output"]} for r in scales
            ],
        ),
    )
    print(
        name,
        pairs[pairs.method == FIVE][["attack", "original", "n", "before_rate", "after_rate"]]
        .round(2)
        .to_string(index=False),
        flush=True,
    )


def aggregate():
    if not all((DEST / name / "shift_paired.csv").exists() for name in MODELS):
        return
    q = save(joined("shift_paired"), "shift_paired")
    n = save(joined("shift_normal"), "shift_normal")
    save(joined("shift_peaks"), "shift_peaks")
    require(q[q.method == FIVE].original.sum() == OPT["total_success"], "strict denominators")
    rows = []
    for model in ["macro", *MODELS]:
        a = q if model == "macro" else q[q.model == model]
        b = n if model == "macro" else n[n.model == model]
        for tag in [*TAGS, "all", "four", "eight", "l2"]:
            subset = {"all": TAGS, "four": TAGS[:3], "eight": TAGS[3:6], "l2": TAGS[6:]}.get(
                tag, [tag]
            )
            for method, group in a[a.attack.isin(subset)].groupby("method"):
                valid = group.n > 0
                clean = b[b.method == method]
                rates = group[["before_rate", "after_rate", "delta"]].mean() if valid.all() else {}
                rows.append(
                    dict(
                        model=model,
                        method=method,
                        attack=tag,
                        **rates,
                        **{
                            k: group[k].sum()
                            for k in [
                                "original",
                                "n",
                                "before",
                                "after",
                                "gained",
                                "lost",
                                "both",
                                "neither",
                                "clean_wrong",
                                "attack_correct",
                            ]
                        },
                        cells=len(group),
                        valid=int(valid.sum()),
                        fpr_before=clean.before_rate.mean(),
                        fpr_after=clean.after_rate.mean(),
                        clean_n=clean.n.sum(),
                        fp_before=clean.before.sum(),
                        fp_after=clean.after.sum(),
                    )
                )
    save(rows, "shift_summary")


if __name__ == "__main__":
    with threadpool_limits(1):
        for model in selection():
            run(model)
        aggregate()
