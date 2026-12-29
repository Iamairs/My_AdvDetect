"""报告全部预置分数。固定阈值、事后同误报比较、按父场景重抽分别计算。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ops073 import OUT, E, base as b
from fit073 import ORIG, SEEDS
from score073 import NAMES
from calibrate073 import CAL, frozen, locked, load, verify_reference
from evaluate073 import groups
import analyze071 as old

REPORT = OUT / "results"
HISTORY = E["previous_scores"]
RULES = {"fixed": "cal_main", "strict": "cal_strict", "source": "cal17_main", "source_strict": "cal17_strict"}
SCANNED = {"same_fp": 0.05, "same_fp1": 0.01}
COMPARISONS = {m: [*E["baselines"][m], m + "_move", "invariant", "proj", "md", "gap"] for m in E["main"]}
COMPARISONS.update(
    old=["old_random", "old_roll", "invariant"], invariant=["invariant_random", "invariant_shuffled"]
)
for name, peers in E["baselines"].items():
    COMPARISONS[name + "_cov"] = [k + "_cov" for k in peers] + [name, "md"]


def save(rows, name):
    REPORT.mkdir(exist_ok=True, parents=True)
    z = pd.DataFrame(rows)
    z.to_csv(REPORT / (name + ".csv"), index=False, encoding="utf-8", float_format="%.16g")
    return z


def panel(seed, ref=None):
    if ref is None:
        ref = old.available(ORIG, False)
    out = {}
    for tag in [*CAL, *groups(seed)]:
        p = load(seed, tag)
        r = ref[tag]
        verify_reference(tag, p, r)
        meta = {k: r[k] for k in ["label", "scene", "ids", *HISTORY]}
        out[tag] = {**p, **meta}
    return out


def cuts(seed, packs):
    own = locked(seed)["limits"]
    previous = b.read(old.OUT / str(ORIG) / "thresholds.json")["limits"]
    result = {}
    for rule, name in RULES.items():
        result[rule] = {**own[name], **{k: previous[name][k] for k in HISTORY}}
    normal = packs["normal"]
    for rule, prob in SCANNED.items():
        fp = int(len(normal["ids"]) * prob)
        result[rule] = {k: float(np.sort(normal[k])[-1 - fp]) for k in result["fixed"]}
        for k, cut in result[rule].items():
            b.check((normal[k] > cut).sum() <= fp, "ties")
    return result


def group_type(tag):
    if tag in CAL:
        return "calibration"
    if tag in old.CONTROLS:
        return "control"
    if tag in old.STORAGE:
        return "storage"
    if tag in old.DIRECT:
        return "direct"
    return "transfer"


def detail(seed, packs, limits):
    base = packs["normal"]
    wrong = base["label"] != base["pred"]
    output = []
    for tag, r in packs.items():
        role = group_type(tag)
        sel = {tag: np.ones(len(r["ids"]), dtype=bool)}
        errors = r["label"] != r["pred"]
        if tag == "normal":
            sel.update(mistakes=errors, correct=~errors)
        if tag == "external":
            sel.update(unseen_wrong=errors, unseen_correct=~errors)
        pos = role in ("direct", "transfer", "storage")
        if pos:
            idx = old.paired(r, base)
        for key in next(iter(limits.values())):
            stat = {}
            if pos:
                val = r[key]
                stat = dict(
                    auroc=old.auc(val, base[key]),
                    auc_mistake=old.auc(val, base[key][wrong]),
                    auc_correct=old.auc(val, base[key][~wrong]),
                    auc_matched=old.auc(val, base[key][idx]),
                    above_own=int((val > base[key][idx]).sum()),
                )
            for part, mask in sel.items():
                x = r[key][mask]
                for rule, d in limits.items():
                    hit = x > d[key]
                    q = dict(
                        seed=seed,
                        method=key,
                        rule=rule,
                        group=part,
                        role=role if part == tag else "subset",
                        n=len(x),
                        k=int(hit.sum()),
                        rate=hit.mean(),
                        threshold=float(d[key]),
                        **stat,
                    )
                    if pos:
                        q["new_tp"] = int((hit & (base[key][idx] <= d[key])).sum())
                    output.append(q)
    return output


def bootstrap(packs, limits, comparisons=COMPARISONS):
    cfg = E["bootstrap"]
    scenes = np.unique(packs["normal"]["scene"])
    rng = np.random.default_rng(cfg["seed"])
    weights = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=cfg["count"]).astype(
        float
    )
    subjects = {
        **old.GROUPS,
        **{tag: [tag] for tag in old.CONTROLS + old.DIRECT + sum(old.TRANSFER.values(), [])},
    }
    keys = list(dict.fromkeys([*comparisons, *sum(comparisons.values(), [])]))
    results = []
    for rule in ("fixed", "same_fp"):
        blocks = {}
        for tag, p in packs.items():
            if tag in CAL or tag in old.STORAGE:
                continue
            idx = np.searchsorted(scenes, p["scene"])
            np.testing.assert_array_equal(scenes[idx], p["scene"])
            flags = np.column_stack([p[k] > limits[rule][k] for k in keys])
            count = np.zeros((len(scenes), len(keys)))
            np.add.at(count, idx, flags.astype(float))
            n = weights @ np.bincount(idx, minlength=len(scenes))
            hits = weights @ count
            blocks[tag] = (
                flags.mean(0),
                np.divide(hits, n[:, None], out=np.full_like(hits, np.nan), where=n[:, None] > 0),
            )
        for group, tags in subjects.items():
            val, boot = [np.mean(x, axis=0) for x in zip(*(blocks[t] for t in tags))]
            for m, refs in comparisons.items():
                j = keys.index(m)
                for control in ["none", *refs]:
                    k = None if control == "none" else keys.index(control)
                    diff = val[j] - (0 if k is None else val[k])
                    samples = boot[:, j] - (0 if k is None else boot[:, k])
                    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
                    results.append(
                        dict(
                            rule=rule,
                            group=group,
                            method=m,
                            reference=control,
                            value=diff,
                            lo=lo,
                            hi=hi,
                            valid=int(np.isfinite(samples).sum()),
                        )
                    )
    return results


def screening(summary):
    orig = summary[summary.seed == SEEDS[0]]
    fixed = orig[orig.rule == "fixed"].set_index("method")
    even = orig[orig.rule == "same_fp"].set_index("method")
    threshold = E["threshold"]
    rows = []
    for m, peers in E["baselines"].items():
        ref = even.loc[peers, "direct8"].idxmax()
        delta = even.loc[m, "direct8"] - even.loc[ref, "direct8"]
        transfer = min(even.loc[m, k] for k in old.TRANSFER)
        max_control = fixed.loc[m, old.CONTROLS[1:]].astype(float).max()
        criteria = [
            delta >= threshold["min_gain_points"] / 100,
            even.loc[m, "direct8"] >= threshold["min_direct8"],
            transfer >= threshold["min_transfer6"],
            max_control <= threshold["max_control"],
        ]
        rows.append(
            dict(
                method=m,
                control=ref,
                gain=delta,
                direct=even.loc[m, "direct8"],
                lower_transfer=transfer,
                max_control=max_control,
                passed=sum(bool(c) for c in criteria),
                expand=all(criteria),
            )
        )
    return rows


def main():
    frozen()
    rows = []
    prev = old.available(ORIG, False)
    for seed in SEEDS:
        p = panel(seed, prev)
        limits = cuts(seed, p)
        rows.extend(detail(seed, p, limits))
        if seed == SEEDS[0]:
            save(bootstrap(p, limits), "intervals")
    d = save(rows, "detail")
    s = save(old.summary(d), "summary")
    gates = save(screening(s), "gates")
    cols = ["method", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS, "mistakes"]
    for rule in ("fixed", "same_fp"):
        z = s[
            (s.seed == SEEDS[0])
            & (s.rule == rule)
            & (s.method.isin([k for k in NAMES if not k.endswith(("_map", "_move"))] + HISTORY))
        ]
        print(rule, z[cols].round(4).to_string(index=False), sep="\n")
    print(gates.to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
