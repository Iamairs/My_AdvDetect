"""只读冻结结果。统一计算诊断性误报限制，并保留各方法原始阈值。"""

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

import analyze073 as core
from ops073 import HERE, E, base as b
from fit073 import SEEDS, ORIG
from analyze073 import old, save, REPORT, CAL
import pairs073
import orient073
import measure_g073
import measure_h073
import conditional073
import repeated073
import measure_k073

CHECKS = yaml.safe_load((HERE / "checks.yaml").read_text(encoding="utf-8"))
V = CHECKS["confidence"]
MODULES = [
    (pairs073, pairs073.read_pair),
    (orient073, orient073.read_direction),
    (measure_g073, measure_g073.read_result),
    (measure_h073, measure_h073.read_result),
    (conditional073, conditional073.read_result),
    (repeated073, repeated073.read_result),
    (measure_k073, measure_k073.read_result),
]
SOURCES = ["", "extra_", "g_", "h_", "i_", "j_", "k_"]


def locks():
    return {"base": core.frozen(), **{m.__name__: m.fixed() for m, _ in MODULES}}


def panel(seed, original=None):
    p = core.panel(seed, original)
    limits = core.cuts(seed, p)
    for mod, load in MODULES:
        more = mod.check_cal(seed)
        keys = more["names"]
        b.check(not set(keys) & set(limits["fixed"]), "duplicate name")
        for tag, v in p.items():
            obs = load(seed, tag)
            if "z" in obs:
                np.testing.assert_array_equal(v["z"], obs["z"])
            for k in keys:
                b.check(len(v["ids"]) == len(obs[k]) and np.isfinite(obs[k]).all(), k)
            # Avoid overwriting previous response values with shared references.
            v.update({k: t for k, t in obs.items() if k not in v})
        for rule, label in core.RULES.items():
            limits[rule].update(more["limits"][label])
        for rule, rate in core.SCANNED.items():
            for k in keys:
                limits[rule][k] = threshold(p["normal"][k], rate)
    return p, limits


def threshold(q, rate):
    return float(np.partition(q, -1 - int(rate * len(q)))[-1 - int(rate * len(q))])


def restricted(p, keys):
    if not set(V["guard_controls"]).issubset(p):
        return {}
    cuts = {}
    for rule, rate in (("guard", V["control_rate"]), ("all5", V["extra_rate"])):
        cuts[rule] = {
            key: max(
                [threshold(p["normal"][key], V["normal_rate"])]
                + [threshold(p[tag][key], rate) for tag in V["guard_controls"]]
            )
            for key in keys
        }
    return cuts


def weighted_order(values, weight, alpha):
    # Weighted empirical quantiles with whole scenes drawn repeatedly, allowing tied scores.
    order = values.argsort()
    counts = np.cumsum(weight[:, order], axis=1)
    target = counts[:, -1] - np.floor(alpha * counts[:, -1]).astype(int)
    return values[order[np.argmax(counts >= target[:, None], axis=1)]]


def sampled_rates(scores, weight, thresholds):
    order = scores.argsort()
    cnt = np.cumsum(weight[:, order], axis=1)
    pos = np.searchsorted(scores[order], thresholds, side="right")
    expected = np.pad(cnt, ((0, 0), (1, 0)))[np.arange(len(pos)), pos]
    total = cnt[:, -1]
    return np.divide(total - expected, total, out=np.full(len(pos), np.nan), where=total > 0)


def resample(p, lm):
    # The same integer scene multiplicities are used for every method, group and threshold.
    rng = np.random.default_rng(V["paired_scene_seed"])
    scenes = np.unique(p["normal"]["scene"])
    weights = rng.multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=E["bootstrap"]["count"]
    ).astype(np.int16)
    by_group = {k: weights[:, np.searchsorted(scenes, v["scene"])] for k, v in p.items() if k not in CAL}
    tags = old.DIRECT + sum(old.TRANSFER.values(), []) + old.CONTROLS
    groups = {**old.GROUPS, **{t: [t] for t in old.CONTROLS}}
    boot = {}
    rates = {}
    for key in V["methods"]:
        values = p["normal"][key]
        t = weighted_order(values, by_group["normal"], V["normal_rate"])
        for i in [0, 1, len(weights) - 1]:
            expanded = np.repeat(values, by_group["normal"][i])
            b.check(t[i] == threshold(expanded, V["normal_rate"]), "weighted threshold")
        limits = [weighted_order(p[k][key], by_group[k], V["control_rate"]) for k in V["guard_controls"]]
        for rule, cuts in (("same_fp", t), ("guard", np.maximum.reduce([t, *limits]))):
            cell = {k: sampled_rates(p[k][key], by_group[k], cuts) for k in tags}
            raw = {k: (p[k][key] > lm[rule][key]).mean() for k in tags}
            for group, conditions in groups.items():
                idx = (rule, key, group)
                boot[idx] = np.mean([cell[t] for t in conditions], axis=0)
                rates[idx] = np.mean([raw[t] for t in conditions])
    rows = []
    for idx, x in boot.items():
        rule, key, group = idx
        refs = [
            *V["reference"],
            "sensor_class_independent",
            "class_state",
            "sensor_score_independent",
            "score_state",
        ]
        for ref in ["none", *refs]:
            if ref == key:
                continue
            j = (rule, ref, group)
            arr = x - (0 if ref == "none" else boot[j])
            val = rates[idx] - (0 if ref == "none" else rates[j])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            rows.append(
                dict(
                    group=group,
                    method=key,
                    rule=rule,
                    reference=ref,
                    value=val,
                    lo=lo,
                    hi=hi,
                    valid=int(np.isfinite(arr).sum()),
                )
            )
    return rows


def dataset(name):
    return pd.concat(
        [
            pd.read_csv(REPORT / (part + name + ".csv"), encoding="utf-8", float_precision="round_trip")
            for part in SOURCES
        ],
        ignore_index=True,
    )


def quantify(packs, cuts):
    rows = []
    p = packs[SEEDS[0]]
    lm = cuts[SEEDS[0]]
    for key in lm["fixed"]:
        for tag in old.STORAGE:
            q = p[tag]
            orig = p[tag.split("__")[1]]
            v, i, j = np.intersect1d(q["ids"], orig["ids"], return_indices=True)
            b.check(len(v) == len(q["ids"]), "q8 intersection")
            a = orig[key][j] > lm["fixed"][key]
            c = q[key][i] > lm["fixed"][key]
            rows.append(
                dict(
                    method=key,
                    group=tag,
                    before=len(orig["ids"]),
                    n=len(v),
                    lost=len(orig["ids"]) - len(v),
                    original_hit=int(a.sum()),
                    rounded_hit=int(c.sum()),
                    new=int((c & ~a).sum()),
                    removed=int((a & ~c).sum()),
                )
            )
    save(rows, "storage")
    rows = []
    s = SEEDS[1]
    for tag in packs[s]:
        if tag in CAL:
            continue
        for k in lm["fixed"]:
            a = p[tag][k] > lm["fixed"][k]
            c = packs[s][tag][k] > cuts[s]["fixed"][k]
            rows.append(
                dict(
                    method=k,
                    group=tag,
                    n=len(a),
                    primary=int(a.sum()),
                    second=int(c.sum()),
                    both=int((a & c).sum()),
                    changed=int((a != c).sum()),
                )
            )
    save(rows, "stability")


def main():
    state = locks()
    orig = old.available(ORIG, False)
    packs = {}
    cutoffs = {}
    rows = []
    for seed in SEEDS:
        p, lm = panel(seed, orig)
        keys = lm["fixed"]
        b.check(set(V["methods"]) <= set(keys), "diagnostic methods")
        sub = restricted(p, keys)
        lm.update(sub)
        if sub:
            rows.extend(core.detail(seed, p, sub))
        packs[seed], cutoffs[seed] = p, lm
        if seed == SEEDS[0]:
            save(resample(p, lm), "scene_refit")
    quantify(packs, cutoffs)
    guard = save(rows, "guard_detail")
    guard_s = save(old.summary(guard), "guard_summary")
    all_s = save(pd.concat([dataset("summary"), guard_s], ignore_index=True), "all_summary")
    all_d = save(pd.concat([dataset("detail"), guard], ignore_index=True), "all_detail")
    b.check(not all_d.duplicated(["seed", "method", "rule", "group"]).any(), "duplicate results")
    b.check(not all_s.duplicated(["seed", "method", "rule"]).any(), "duplicate summaries")
    b.check(locks() == state, "recheck all")
    print("summary", all_s.shape, "detail", all_d.shape)
    z = all_s[(all_s.seed == SEEDS[0]) & (all_s.rule == "guard") & all_s.method.isin(V["methods"])]
    print(z[["method", "direct8", *old.TRANSFER, *old.CONTROLS]].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
