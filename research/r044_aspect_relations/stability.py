"""Scene splits with a new fit and calibration; paired scene bootstrap on fixed decisions."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from settings import DEST, MODELS, OPT, OUT, REF, TAGS, bound_pack, require
from catalog import ASPECT, FIVE
from reports_io import CONTROL, FOLLOWUP, GROUPS, check_run, joined, layout, read, save, selection
from relations import RelationFits
from common import threshold
from evaluate import inputs
from decision import split_ids, fold_array

STATS = OPT["statistics"]
REPEATS = CONTROL["repeats"] + FOLLOWUP["repeat_add"]
BOOT = STATS["methods"] + FOLLOWUP["bootstrap_add"]
REFS = [ASPECT, FIVE, *FOLLOWUP["reference_add"]]


def repeat_setup(name):
    c = read(name, "context")
    idx = layout(c)
    fixed = read(name, "scores", [k for k in REPEATS if k not in [FIVE, "raw", "rel_ridge"]])
    prof = read(name, "profiles", ["early", "middle", "deep"])
    fits = RelationFits(prof["early"], prof["middle"], prof["deep"])
    _, old, _, ids, _, _, _ = inputs(name)
    external = bound_pack(OUT / "controls" / name / "external.npz")
    require(np.array_equal(c["ids"][: len(ids)], ids), name)
    prior = {k: np.r_[old[k], external[k]] for k in ["view_late", "centered", "flip", "overlap"]}
    conflict = ((prior["flip"] == 1) & (prior["overlap"] > 0)).astype(float)
    require(
        np.array_equal(conflict, np.floor(read(name, "scores", ["raw"])["raw"])), "raw priority"
    )
    return c, idx, fixed, fits, prior, conflict


def resplit(c, idx, fixed, fits, prior, conflict, seed):
    normal = c["scene"][idx["normal"]]
    parts = split_ids(normal, seed)
    by_scene = dict(zip(normal, fold_array(len(normal), parts)))
    folds = np.array([by_scene[scene] for scene in c["scene"]])
    alarms = {k: np.empty(len(folds), dtype=bool) for k in REPEATS}
    records = []
    for f in range(OPT["folds"]):
        train, cal = parts[(f + 2) % 3], parts[(f + 1) % 3]
        test = np.flatnonzero(folds == f)
        query = np.r_[cal, test]
        vals = {k: z[query] for k, z in fixed.items()}
        vals.update(fits.mappings(train, query, only_primary=True))
        units = {}
        for key, data, pair in [
            (FIVE, prior, ["view_late", "centered"]),
            ("raw", fixed, ["curvature_late", "curvature_logits"]),
        ]:
            units.update(
                {k: np.quantile(data[k][train], OPT["curvature"]["normal_quantile"]) for k in pair}
            )
            peak = np.maximum(*[data[k][query] / units[k] for k in pair])
            vals[key] = conflict[query] + peak / (1 + peak)
        require(set(vals) == set(REPEATS), "repeated methods")
        for key, value in vals.items():
            cut = threshold(value[: len(cal)])
            alarms[key][test] = value[len(cal) :] > cut
            records.append(
                dict(
                    seed=seed,
                    fold=f,
                    method=key,
                    threshold=cut,
                    fit=len(train),
                    cal=len(cal),
                    evaluation=len(parts[f]),
                    **units,
                )
            )
    return alarms, records


def repeat_model(name):
    data = repeat_setup(name)
    c, idx = data[:2]
    base_flags = read(name, "flags", REPEATS)
    repeat_rows, cuts = [], []
    start = STATS["repeat_seed"]
    for seed in [OPT["seed"], *range(start, start + STATS["repeat_splits"])]:
        flags, lines = resplit(*data, seed)
        if seed == OPT["seed"]:
            for key, z in flags.items():
                require(np.array_equal(z, base_flags[key]), (name, key, "main split replay"))
            continue
        cuts.extend(lines)
        for key, z in flags.items():
            normal, external = idx["normal"], idx["external"]
            for tag in TAGS:
                j = idx[tag]
                i = c["ids"][j]
                valid = j[c["success"][j]]
                repeat_rows.append(
                    dict(
                        model=name,
                        seed=seed,
                        method=key,
                        attack=tag,
                        tp=z[valid].sum(),
                        pos=len(valid),
                        tpr=100 * z[valid].mean(),
                        fp=z[i].sum(),
                        n=len(i),
                        fpr=100 * z[i].mean(),
                        regular=100 * z[normal].mean(),
                        external=100 * z[external].mean(),
                    )
                )
    repeat = save(repeat_rows, "repeat", model=name)
    save(cuts, "repeat_cutoffs", model=name)
    # Verify both fits against the previously published allocations for each seed.
    old = pd.read_csv(REF / "repeat.csv")
    old = old[(old.model == name) & old.method.isin([FIVE, "raw"])]
    join = ["model", "seed", "attack", "method"]
    result = repeat.set_index(join).loc[old.set_index(join).index]
    require(len(old) == STATS["repeat_splits"] * len(TAGS) * 2, "repeat history")
    for metric in ["tpr", "fpr"]:
        np.testing.assert_allclose(result[metric], old[metric], rtol=0, atol=1e-10)
    print(name, len(repeat), "repeat rows", len(result), "prior checks", flush=True)


def scene_counts(scenes, c, idx, methods, flags):
    """Shape: panels by scenes by (denominator + hits). Same scenes for all models."""
    ix = np.searchsorted(scenes, c["scene"])
    require(np.array_equal(scenes[ix], c["scene"]), "shared scenes")
    panels = {k: idx[k][c["success"][idx[k]]] for k in TAGS}
    panels.update(normal=idx["normal"], external=idx["external"])
    res = []
    for j in panels.values():
        hits = np.column_stack([np.ones(len(j)), *[flags[k][j] for k in methods]])
        mat = np.zeros((len(scenes), 1 + len(methods)))
        np.add.at(mat, ix[j], hits)
        res.append(mat)
    return np.stack(res)


def bootstrap_models(names=MODELS):
    scenes = np.unique(read(names[0], "context", ["scene"])["scene"])
    rng = np.random.default_rng(STATS["bootstrap_seed"])
    weights = rng.multinomial(
        len(scenes), np.ones(len(scenes)) / len(scenes), size=STATS["scene_draws"]
    )
    weights = np.vstack([np.ones(len(scenes)), weights])
    panels = []
    for name in names:
        c = read(name, "context")
        counts = scene_counts(scenes, c, layout(c), BOOT, read(name, "flags", BOOT))
        sampled = weights @ counts
        require(np.min(sampled[:, :, 0]) > 0, "empty resample")
        rates = 100 * sampled[:, :, 1:] / sampled[:, :, :1]
        panels.append(rates)
    panels = np.stack(panels)
    # Models and conditions have equal weights. They share every sampled scene count.
    totals = np.concatenate([panels, panels.mean(0, keepdims=True)], 0)
    result = []
    q = CONTROL["confidence"]
    for name, group in zip([*names, "macro"], totals, strict=True):
        metrics = {
            key: group[[TAGS.index(t) for t in tags]].mean(0) for key, tags in GROUPS.items()
        }
        metrics.update(normal=group[-2], external=group[-1])
        for key, mat in metrics.items():
            for base in REFS:
                diff = mat - mat[:, BOOT.index(base), None]
                lower, upper = np.quantile(diff[1:], q, axis=0)
                for j, method in enumerate(BOOT):
                    result.append(
                        dict(
                            model=name,
                            method=method,
                            metric=key,
                            baseline=base,
                            point=mat[0, j],
                            reference=mat[0, BOOT.index(base)],
                            delta=diff[0, j],
                            low=lower[j],
                            high=upper[j],
                            draws=len(weights) - 1,
                            scenes=len(scenes),
                        )
                    )
    return pd.DataFrame(result), scenes, weights[1:].astype("int16")


def summary(frame):
    rows = []
    for key in [*GROUPS, "normal", "external"]:
        which = (
            frame[frame.attack.isin(GROUPS[key])]
            if key in GROUPS
            else frame[frame.attack == TAGS[0]]
        )
        metric = "tpr" if key in GROUPS else ("regular" if key == "normal" else key)
        a = which.groupby(["model", "seed", "method"])[metric].mean().unstack()
        blocks = [(name, block.droplevel(0)) for name, block in a.groupby(level=0)]
        blocks.append(("macro", a.groupby(level=1).mean()))
        for name, mat in blocks:
            for base in REFS:
                for k in REPEATS:
                    v = mat[k]
                    d = v - mat[base]
                    rows.append(
                        dict(
                            model=name,
                            metric=key,
                            method=k,
                            baseline=base,
                            repeats=len(d),
                            mean=v.mean(),
                            minimum=v.min(),
                            maximum=v.max(),
                            delta=d.mean(),
                            low=d.min(),
                            high=d.max(),
                            positive=(d > 0).sum(),
                            negative=(d < 0).sum(),
                        )
                    )
    return pd.DataFrame(rows)


def aggregate():
    if not all((DEST / name / "repeat.csv").exists() for name in MODELS):
        return
    repeats = joined("repeat")
    save(repeats, "repeat")
    save(joined("repeat_cutoffs"), "repeat_cutoffs")
    save(summary(repeats), "repeat_summary")
    table, scenes, w = bootstrap_models()
    np.savez(DEST / "scene_draws.npz", scenes=scenes, weights=w)
    save(table, "bootstrap")
    print(
        table[(table.model == "macro") & (table.metric == "all") & (table.baseline == FIVE)]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        for model in selection():
            check_run(model)
            repeat_model(model)
        aggregate()
