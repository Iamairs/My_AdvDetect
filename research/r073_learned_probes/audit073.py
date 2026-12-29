"""另用成对比较核验全部 AUROC、用计数核验阈值和汇总。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import panels073 as full
from panels073 import b, REPORT, old, ORIG, SEEDS, core, V
from ops073 import OUT


def table(name):
    return pd.read_csv(REPORT / (name + ".csv"), encoding="utf-8", float_precision="round_trip")


def score_auc(positive, negative):
    # Count strict wins and half of ties; does not use the ranking implementation in r071.
    z = np.sort(negative)
    a = np.searchsorted(z, positive, side="left")
    c = np.searchsorted(z, positive, side="right")
    return (a + c).sum() / (2 * len(positive) * len(negative))


def check_ranks(values, limits):
    n = 0
    for rule, cuts in limits.items():
        rate = 0.01 if rule.endswith("strict") else 0.05
        ref = rule.rsplit("_", 1)[0]
        for key, c in cuts.items():
            x = values[ref][key]
            pos = int((len(x) + 1) * rate)
            val = np.sort(x)[::-1][pos - 1]
            b.check(val == c, ("order", key, rule))
            n += 1
    return n


def masks(p, tag):
    if tag in p:
        return p[tag], slice(None)
    q = p["external" if tag.startswith("unseen_") else "normal"]
    ok = q["label"] == q["pred"]
    b.check(tag in ("unseen_correct", "correct", "unseen_wrong", "mistakes"), tag)
    return q, (ok if tag.endswith("correct") else ~ok)


def independent_threshold(p, key, rule):
    def sorted_at(tag, rate):
        v = p[tag][key]
        return np.sort(v)[::-1][int(rate * len(v))]

    if rule in ("guard", "all5"):
        rate = 0.10 if rule == "guard" else 0.05
        return max([sorted_at("normal", 0.05)] + [sorted_at(t, rate) for t in V["guard_controls"]])
    return sorted_at("normal", 0.01 if rule == "same_fp1" else 0.05)


def numeric(detail, summary, seed, p, lm):
    normal = p["normal"]
    wrong = normal["pred"] != normal["label"]
    b.check(wrong.sum() == 10 and len(wrong) == 472, "normal")
    if seed == SEEDS[0]:
        counts = {k: int(sum(len(p[t]["ids"]) for t in ts)) for k, ts in old.GROUPS.items()}
        b.check([counts[k] for k in ["direct8", *old.TRANSFER]] == [3374, 851, 455], "common denominators")
        b.check(sum(len(m["ids"]) for tag, m in p.items() if tag not in core.CAL) == 8429, "all 29")
    cal_count = check_ranks(p, core.locked(seed)["limits"])
    history = b.read(old.OUT / str(ORIG) / "thresholds.json")["limits"]
    cal_count += check_ranks(p, {r: {k: v[k] for k in core.HISTORY} for r, v in history.items()})
    for module, reader in full.MODULES:
        meta = module.check_cal(seed)
        for tag in meta["cal"]:
            if tag.startswith("mixed_"):
                p[tag] = reader(seed, tag)
        cal_count += check_ranks(p, meta["limits"])
    lm.update(full.restricted(p, lm["fixed"]))
    from repeated073 import check_cal

    for name, label in core.RULES.items():
        lm["mixed_" + name] = check_cal(seed)["limits"]["mixed_" + label]
    for rule in lm.keys() & {"same_fp", "same_fp1", "guard", "all5"}:
        for key, c in lm[rule].items():
            b.check(independent_threshold(p, key, rule) == c, ("scan", rule, key))
    raw = detail[detail.seed == seed]
    agg = summary[summary.seed == seed]
    cells = {}
    au = {}
    test = 0
    for row in raw.itertuples():
        obs, mask = masks(p, row.group)
        key = row.method
        idx = (key, row.group)
        x = obs[key][mask]
        cut = lm[row.rule][key]
        cnt = int((x > cut).sum())
        b.check(len(x) == row.n and row.k == cnt, (row.group, key, row.rule))
        b.check(
            abs(row.rate - cnt / len(x)) < 1e-12 and np.isclose(cut, row.threshold, rtol=1e-12, atol=1e-14),
            "rate",
        )
        cells[key, row.group, row.rule] = cnt / len(x)
        if row.role in ("direct", "transfer", "storage"):
            if idx not in au:
                au[idx] = score_auc(x, normal[key])
                test += 1
            b.check(abs(au[idx] - row.auroc) < 1e-12, "AUROC")
            if row.rule == "fixed":
                b.check(abs(score_auc(x, normal[key][wrong]) - row.auc_mistake) < 1e-12, "AUROC vs mistakes")
    summaries = 0
    for row in agg.itertuples():
        k, r = row.method, row.rule
        for key, tags in old.GROUPS.items():
            if set(tags).issubset(p.keys()):
                rate = np.mean([cells[k, t, r] for t in tags])
                auc = np.mean([au[k, t] for t in tags])
                b.check(
                    abs(rate - getattr(row, key)) < 1e-12 and abs(auc - getattr(row, "auc_" + key)) < 1e-12,
                    "macro",
                )
                summaries += 1
        for tag in old.CONTROLS:
            if tag in p:
                b.check(abs(cells[k, tag, r] - getattr(row, tag)) < 1e-12, "controls")
    expected = (len(core.groups(seed)) + len(core.CAL) + 4) * sum(map(len, lm.values()))
    b.check(expected == len(raw) and len(agg) == sum(map(len, lm.values())), "coverage")
    return dict(
        methods=len(lm["fixed"]), thresholds=cal_count, counts=len(raw), auroc=test, summary_pairs=summaries
    )


def reproduce_mechanism():
    from stages071 import unpack

    obs = unpack(OUT / "mechanism.npz")
    b.check(len(obs["learned_local"]) == 64, "dev")
    for k in ("random", "flip0", "flip1", "flip2"):
        np.testing.assert_allclose(obs[k + "_local"], obs["learned_local"], rtol=1e-5, atol=1e-10)
    b.check(obs["learned_linear"].mean() > obs["random_linear"].mean(), "linear")
    b.check(obs["learned_finite"].mean() < obs["random_finite"].mean(), "finite")


def main():
    locks = full.locks()
    d, s = table("all_detail"), table("all_summary")
    previous = old.available(ORIG, False)
    report = {}
    for seed in SEEDS:
        p, lm = full.panel(seed, previous)
        report[str(seed)] = numeric(d, s, seed, p, lm)
        print("checked", seed, report[str(seed)], flush=True)
    reproduce_mechanism()
    b.check(full.locks() == locks, "freeze changed")
    b.write(
        REPORT / "numeric_audit.json",
        dict(
            data=report,
            locks=locks,
            files={
                k: b.digest(REPORT / k)
                for k in ("all_detail.csv", "all_summary.csv", "scene_refit.csv", "stability.csv", "storage.csv")
            },
        ),
    )
    print("verified", flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
