"""Paired uncertainty checks for the post hoc score. No refitting on changed inputs."""

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from settings import DEST, HERE, OPT, OUT, TAGS, bound_pack, require, read_json
from reports_io import GROUPS, CONTROL, read, save, layout, selection
from relative_peak import BASES, METHOD, selected_rows
from shift import additional_orbit
from decision import split_ids
from common import threshold
from orbit import score
from catalog import FIVE

SPEC = yaml.safe_load((HERE / "relative_analysis.yaml").read_text("utf-8"))
STATS = OPT["statistics"]
METHODS = [METHOD, *SPEC["interval_baselines"]]
require(set(METHODS[1:]) == set(BASES), "relative comparators")
FIXED = [key for key in METHODS if key not in [FIVE, "maximum"]]
NAMES = [*SPEC["unshifted_groups"], *SPEC["benign_roles"]]
for scope in SPEC["shifted_groups"]:
    NAMES.extend(["before_" + scope, "after_" + scope])


def orbit_packets(name, idx, shifted=False):
    """Use the archived projected deep response, output response and original-center vote."""
    packets = []
    for role in idx:
        if role == "external" and shifted:
            continue
        f = OUT / "orbit" / name / (role + ".npz")
        data = additional_orbit(name, role) if shifted else bound_pack(f)
        packets.append((idx[role], data))
    require(
        np.array_equal(
            np.concatenate([i for i, _ in packets]), np.arange(sum(len(i) for i, _ in packets))
        ),
        "order",
    )
    return {k: np.concatenate([d[k] for _, d in packets]) for k in ("deep", "output", "flips")}


def decisions(c, idx, raw, raw_shift, sites, other, seed):
    """Recalibrate fixed scores and both historical fusions from their normal images only."""
    clean = idx["normal"]
    parts = split_ids(c["scene"][clean], seed)
    original = np.zeros((len(c["role"]), len(METHODS)), dtype=bool)
    moved = np.zeros((len(other["deep"]), len(METHODS)), dtype=bool)
    covered = np.zeros(len(original), dtype=int)
    records = []
    for f, group in enumerate(parts):
        train = clean[parts[(f + 2) % OPT["folds"]]]
        cal = clean[parts[(f + 1) % OPT["folds"]]]
        test = np.flatnonzero(np.isin(c["scene"], np.unique(c["scene"][clean[group]])))
        covered[test] += 1
        use = test[test < len(moved)]
        s = {
            k: np.quantile(sites[k][train, 0], OPT["curvature"]["normal_quantile"])
            for k in ("deep", "output")
        }
        query = np.r_[cal, test]
        fusion = score(sites, query, s, ["standard", "maximum"])
        shifted = score(other, use, s, ["standard", "maximum"])
        for j, key in enumerate(METHODS):
            k = "standard" if key == FIVE else key
            values = raw[key][query] if key in FIXED else fusion[k]
            changed = raw_shift[key][use] if key in FIXED else shifted[k]
            cut = threshold(values[: len(cal)])
            original[test, j] = values[len(cal) :] > cut
            moved[use, j] = changed > cut
            records.append(
                dict(
                    method=key,
                    seed=seed,
                    fold=f,
                    n=len(cal),
                    threshold=cut,
                    view_scale=s["deep"] if key not in FIXED else None,
                    output_scale=s["output"] if key not in FIXED else None,
                )
            )
    require(np.all(covered == 1), "same scene held out exactly once")
    return original, moved, records


def panel_indices(c, idx, strict):
    primary = {tag: idx[tag][c["success"][idx[tag]]] for tag in TAGS}
    pairs = {tag: idx[tag][strict[idx[tag]]] for tag in TAGS}
    for key in SPEC["unshifted_groups"]:
        yield key, [(primary[tag], False) for tag in GROUPS[key]]
    for key in SPEC["benign_roles"]:
        yield key, [(idx["external" if key == "external" else "normal"], key == "shift1")]
    for key in SPEC["shifted_groups"]:
        for stage in ("before", "after"):
            yield stage + "_" + key, [(pairs[tag], stage == "after") for tag in GROUPS[key]]


def measure_panels(panels, votes, ix, weights=None):
    """Use one weight per scene, including every model and repeated condition in that scene."""
    results = {}
    cache = {}
    for key, blocks in panels:
        cells = []
        for ids, moved in blocks:
            k = (id(ids), moved)
            if k not in cache:
                data = votes[int(moved)][ids]
                require(len(data) > 0, key)
                if weights is None:
                    rate = data.mean(axis=0)[None, :]
                else:
                    per_scene = np.zeros((weights.shape[1], 1 + data.shape[1]))
                    np.add.at(per_scene, ix[ids], np.column_stack([np.ones(len(ids)), data]))
                    sums = weights @ per_scene
                    require(np.all(sums[:, 0] > 0), ("empty scene draw", key))
                    rate = sums[:, 1:] / sums[:, :1]
                cache[k] = 100 * rate
            cells.append(cache[k])
        results[key] = np.mean(cells, axis=0)
    return np.stack([results[k] for k in NAMES])


def replay(name):
    ctx = read(name, "context")
    idx = layout(ctx)
    sh = read(name, "shift_context")
    relative = read(name, "relative_scores")
    old = [k for k in FIXED if k != METHOD]
    raw = {METHOD: relative["scores"], **read(name, "scores", old)}
    raw_shift = {METHOD: relative["moved"], **read(name, "shift_scores", old)}
    sites = orbit_packets(name, idx)
    other = orbit_packets(name, idx, True)
    panels = list(panel_indices(ctx, idx, sh["strict"]))
    with np.load(DEST / "scene_draws.npz", allow_pickle=False) as pack:
        scenes = pack["scenes"]
        weights = np.vstack((np.ones(len(scenes)), pack["weights"]))
    ix = np.searchsorted(scenes, ctx["scene"])
    require(
        np.array_equal(scenes[ix], ctx["scene"]) and len(weights) == STATS["scene_draws"] + 1,
        "common scene resampling",
    )
    seed0 = STATS["repeat_seed"]
    all_repeats, thresholds = [], []
    history = pd.read_csv(DEST / name / "repeat.csv", encoding="utf-8-sig")
    history = history[history.method.isin(BASES)].set_index(["seed", "attack", "method"])
    expected = read(name, "flags", [*old, FIVE])
    expected[METHOD] = relative["alarm"]
    expected_shift = {METHOD: relative["alarms_shift"], **read(name, "shift_flags", BASES)}
    for seed in [OPT["seed"], *range(seed0, seed0 + STATS["repeat_splits"])]:
        flags, moved, records = decisions(ctx, idx, raw, raw_shift, sites, other, seed)
        thresholds.extend(records)
        if seed == OPT["seed"]:
            for j, key in enumerate(METHODS):
                if key == "maximum":
                    np.testing.assert_array_equal(flags[: len(moved), j], sh["maximum_flag"])
                else:
                    np.testing.assert_array_equal(flags[:, j], expected[key])
                np.testing.assert_array_equal(moved[:, j], expected_shift[key])
            draws = measure_panels(panels, [flags, moved], ix, weights)
            continue
        values = measure_panels(panels, [flags, moved], ix)[:, 0]
        for j, key in enumerate(METHODS):
            all_repeats.append(dict(seed=seed, method=key, **dict(zip(NAMES, values[:, j]))))
            if key not in [METHOD, "maximum"]:
                for t in TAGS:
                    old_row = history.loc[(seed, t, key)]
                    a = idx[t]
                    require(flags[a, j][ctx["success"][a]].sum() == old_row.tp, (seed, key, t))
                    require(flags[ctx["ids"][a], j].sum() == old_row.fp, (seed, key, t))
                np.testing.assert_allclose(
                    values[[NAMES.index("normal"), NAMES.index("external")], j],
                    [old_row.regular, old_row.external],
                    atol=1e-10,
                    rtol=0,
                )
    np.savez(DEST / name / "relative_draws.npz", rates=draws, methods=METHODS, metrics=NAMES)
    save(all_repeats, "relative_repeat", model=name)
    save(thresholds, "relative_cutoffs", model=name)
    print(name, "paired bootstrap and recalibration checked", len(history), flush=True)


def aggregate(names):
    repeat = save(selected_rows("relative_repeat", names), "relative_repeat")
    save(selected_rows("relative_cutoffs", names), "relative_cutoffs")
    matrices = []
    for name in names:
        data = read(name, "relative_draws")
        require(data["methods"].tolist() == METHODS and data["metrics"].tolist() == NAMES, name)
        matrices.append(data["rates"])
    original = pd.read_csv(DEST / "relative_summary.csv", encoding="utf-8-sig")
    original = original.set_index(["model", "scope", "method"])
    shifts = pd.read_csv(DEST / "shift_normal.csv", encoding="utf-8-sig")
    changes = selected_rows("relative_normal", names)
    normal = pd.concat(
        [
            shifts[shifts.method.isin(BASES) & shifts.model.isin(names)],
            changes[(changes.condition == "shift1") & (changes.method == METHOD)],
        ]
    )
    metrics = []
    for name, data in zip([*names, "macro"], [*matrices, np.mean(matrices, 0)], strict=True):
        rep = repeat if name == "macro" else repeat[repeat.model == name]
        for j, metric in enumerate(NAMES):
            v = data[j]
            grid = rep.groupby(["seed", "method"])[metric].mean().unstack()[METHODS]
            require(len(grid) == STATS["repeat_splits"] and grid.notna().all().all(), name)
            for i, k in enumerate(METHODS):
                if metric == "shift1":
                    row = normal[normal.method == k]
                    source = (row if name == "macro" else row[row.model == name]).after_rate.mean()
                elif metric in ("normal", "external"):
                    source = original.loc[(name, "all", k), "fpr" if metric == "normal" else metric]
                elif "_" in metric:
                    which, group = metric.split("_")
                    source = original.loc[(name, group, k), which + "_rate"]
                else:
                    source = original.loc[(name, metric, k), "tpr"]
                np.testing.assert_allclose(v[0, i], source, atol=1e-10, rtol=0)
                if i == 0:
                    continue
                diff = v[:, 0] - v[:, i]
                lo, hi = np.quantile(diff[1:], CONTROL["confidence"])
                d = grid[METHOD] - grid[k]
                lower = metric in SPEC["benign_roles"]
                metrics.append(
                    dict(
                        model=name,
                        metric=metric,
                        method=METHOD,
                        baseline=k,
                        point=v[0, 0],
                        reference=v[0, i],
                        delta=diff[0],
                        low=lo,
                        high=hi,
                        draws=len(diff) - 1,
                        mean=grid[METHOD].mean(),
                        repeat_delta=d.mean(),
                        minimum=d.min(),
                        maximum=d.max(),
                        wins=(d < 0 if lower else d > 0).sum(),
                        repeats=len(d),
                    )
                )
    save(metrics, "relative_stability")


if __name__ == "__main__":
    with threadpool_limits(1):
        selected = selection()
        require(read_json(DEST / "relative_audit.json")["models"] == selected, "analysis coverage")
        for model in selected:
            replay(model)
        aggregate(selected)
