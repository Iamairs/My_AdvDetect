"""逐攻击、按来源等权与配对差值。只读已冻结分数，统计量不回流到检测器。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import study072 as s
import spacing072 as extra
from study072 import a, f, check, digest, read, write, OUT, TAGS, SEED, TESTS, E, G, Rule, Bank

DEST = OUT / "results"
GROUPS = {
    "direct": a.DIRECT,
    "six": a.DIRECT[:6],
    "edge": a.DIRECT[6:],
    "cw": ["cw"],
    "df": ["deepfool"],
    "vgg": a.TRANSFER["vgg19"],
    "vit": a.TRANSFER["vit_tiny_patch16"],
    "vgg4": a.TRANSFER["vgg19"][:3],
    "vgg8": a.TRANSFER["vgg19"][3:],
    "vit4": a.TRANSFER["vit_tiny_patch16"][:3],
    "vit8": a.TRANSFER["vit_tiny_patch16"][3:],
}
FP = [
    "normal",
    "external",
    "mistakes",
    "correct",
    "unseen_correct",
    "noise_8",
    "gaussian4",
    "speckle",
    "brightness",
]
METRICS = list(GROUPS) + FP
MODES = ["fixed", "equal", "strict", "equal1"]
MAIN = Rule("adaptive", s.MAIN)
K32 = Rule("nearest", 32)
K8 = Rule("nearest", 8)
TYP = Rule("typical", s.MAIN)
BLIND = Rule("all")
FULL = Bank("full", 2334)
OLD = Bank("old512", 512)
OLD_FIXED = Bank("old512fixed", 512)


def counts(panel):
    normal = panel["normal"]
    ext = panel["external"]
    wrong = normal["pred"] != normal["label"]
    new_correct = ext["pred"] == ext["label"]
    masks = {k: len(panel[k]["ids"]) for k in TAGS}
    masks.update(
        mistakes=int(wrong.sum()), correct=int((~wrong).sum()), unseen_correct=int(new_correct.sum())
    )
    check(
        [masks[k] for k in ("normal", "mistakes", "external", "unseen_correct")] == [472, 10, 570, 492],
        "controls",
    )
    check(
        [sum(masks[k] for k in GROUPS[g]) for g in ("direct", "vgg", "vit")] == [3374, 851, 455],
        "denominator",
    )
    return masks, wrong, new_correct


def read_source():
    f.archive()
    f.verified_evaluation()
    meta = read(OUT / "scored.json")
    lock = f.lock()
    check(
        meta["freeze"] == digest(s.FROZEN) and meta["inputs"] == digest(OUT / "evaluation.json"),
        "score binding",
    )
    check(meta["tags"] == TAGS and list(meta["outputs"]) == list(lock["config"]), "incomplete")
    panel = a.available(SEED, False)
    check(meta["sizes"] == [len(panel[t]["ids"]) for t in TAGS], "sample counts")
    plus = extra.lock()
    second = read(extra.STAMP)
    check(
        second["freeze"] == digest(extra.FROZEN) and second["inputs"] == meta["inputs"], "supplement snapshot"
    )
    check(
        list(second["outputs"]) == list(plus["config"])
        and second["tags"] == TAGS
        and second["sizes"] == meta["sizes"],
        "supplement groups",
    )
    check(set(meta["outputs"]).isdisjoint(second["outputs"]), "duplicate keys")
    lock["limits"].update(plus["limits"])
    lock["config"].update(plus["config"])
    meta["outputs"].update(second["outputs"])
    return meta, lock, panel


def banks():
    yield from s.banks()
    yield from extra.banks()


def verified_bank(b, meta):
    path = extra.score_path(b) if isinstance(b, extra.Supplement) else s.score_path(b)
    check(digest(path) == meta["outputs"][b.key], "modified scores")
    return extra.read_scores(b) if isinstance(b, extra.Supplement) else s.read_scores(b, meta["freeze"])


def cutoffs(fixed, normal):
    rates = E["nominal_fpr"]
    ordered = np.sort(normal)
    return dict(
        fixed=fixed[0],
        equal=float(ordered[-1 - int(len(normal) * rates[0])]),
        strict=fixed[1],
        equal1=float(ordered[-1 - int(len(normal) * rates[1])]),
    )


def auc(pos, neg):
    v = np.sort(neg)
    lt = np.searchsorted(v, pos, side="left")
    le = np.searchsorted(v, pos, side="right")
    return 50 * float(np.sum(lt + le)) / (len(pos) * len(neg))


def name(rule):
    if rule.kind == "nearest":
        return f"K{rule.arg}"
    if rule.kind == "adaptive":
        return f"D{rule.arg}"
    return {
        "all": "All",
        "typical": "Typical",
        "tight": "Tight",
        "random_drop": "Random",
        "shuffle": "Shuffle",
    }[rule.kind]


def key(bank, rule):
    return bank.key + "__" + rule.key


def collect():
    meta, lock, panel = read_source()
    check(len(TAGS) == 26, "study scope")
    lengths, wrong, new_correct = counts(panel)
    head = [*TAGS, "mistakes", "correct", "unseen_correct"]
    split = np.cumsum(meta["sizes"])[:-1]
    summary, detail, geometry = [], [], []
    keep = {}
    for j, b in enumerate(banks()):
        records = verified_bank(b, meta)
        for r in b.rules():
            identity = key(b, r)
            spec = dict(
                id=identity,
                family=b.family,
                n=b.n,
                seed=b.seed,
                rule=name(r),
                gap=r.gap,
                bias=r.bias,
                rep=r.rep,
            )
            obs = records[r.key]
            check(obs.shape == (sum(meta["sizes"]), 5) and np.isfinite(obs).all(), identity)
            if r.gap and r.kind != "random_drop":
                check(obs[:, 2].min() >= r.gap, "gap")
            test = dict(zip(TAGS, np.split(obs[:, 0], split), strict=True))
            test["mistakes"] = test["normal"][wrong]
            test["correct"] = test["normal"][~wrong]
            test["unseen_correct"] = test["external"][new_correct]
            cols = cutoffs(lock["limits"][identity], test["normal"])
            if b.family in ("full", "old512", "old512fixed", "fine") or r in (K32, MAIN, K8, TYP, BLIND):
                keep[identity] = obs[:, 0].copy()
            # Coverage is a property of the available references. It is never used to filter a test image.
            regions = np.split(obs, split)
            for subset, chunk in [
                ("normal", regions[0]),
                ("external", regions[1]),
                ("attacks", np.vstack(regions[6:])),
            ]:
                geometry.append(
                    dict(
                        **spec,
                        subset=subset,
                        count=len(chunk),
                        typical=lock["config"][b.key]["typical"],
                        k_min=int(chunk[:, 1].min()),
                        k_med=np.median(chunk[:, 1]),
                        k_mean=chunk[:, 1].mean(),
                        k_max=int(chunk[:, 1].max()),
                        near_med=np.median(chunk[:, 2]),
                        far_med=np.median(chunk[:, 3]),
                        far_q90=np.quantile(chunk[:, 3], 0.90),
                        grid_far_med=np.median(chunk[:, 4]),
                        none20=100 * (chunk[:, 2] > 20).mean(),
                        reaches90=100 * (chunk[:, 3] > 90).mean(),
                        outside20=100 * (chunk[:, 4] > 20).mean(),
                    )
                )
            areas = {t: auc(test[t], test["normal"]) for t in TESTS}
            area_group = {"auc_" + g: float(np.mean([areas[k] for k in keys])) for g, keys in GROUPS.items()}
            hits = {m: {t: int((vals > cut).sum()) for t, vals in test.items()} for m, cut in cols.items()}
            check(hits["equal"]["normal"] <= 23 and hits["equal1"]["normal"] <= 4, "error budget")
            for mode, h in hits.items():
                rates = {t: 100 * h[t] / lengths[t] for t in head}
                values = {g: float(np.mean([rates[k] for k in keys])) for g, keys in GROUPS.items()}
                summary.append(
                    dict(
                        **spec,
                        mode=mode,
                        cut=cols[mode],
                        **values,
                        **area_group,
                        **{t: rates[t] for t in FP},
                        normal_fp=h["normal"],
                        external_fp=h["external"],
                        mistake_fp=h["mistakes"],
                        unseen_correct_fp=h["unseen_correct"],
                    )
                )
            for t in head:
                detail.append(
                    dict(
                        **spec,
                        tag=t,
                        rows=lengths[t],
                        **{m: h[t] for m, h in hits.items()},
                        auc=areas.get(t, np.nan),
                    )
                )
        if j % 40 == 0:
            print("Checked", b.key, len(detail), "conditions", flush=True)
    df = pd.DataFrame(summary)
    check(
        df.id.nunique() == len(lock["limits"]) and len(df) == len(MODES) * len(lock["limits"]),
        "missing configurations",
    )
    return df, pd.DataFrame(detail), pd.DataFrame(geometry), keep, panel, meta


def aggregate(summary, geometry):
    dims = ["family", "n", "rule", "gap", "offset"]
    summary["offset"] = summary.bias.abs()
    geometry["offset"] = geometry.bias.abs()
    fields = [*METRICS, *["auc_" + g for g in GROUPS]]
    groups = summary.groupby([*dims, "mode"], sort=False)
    table = groups[fields].mean()
    table["repeats"] = groups.size()
    extra = ["direct", "edge", "vgg", "vit", "external", "normal"]
    table = table.join(groups[extra].std().fillna(0).add_suffix("_sd"))
    table = table.join(groups[extra].min().add_suffix("_min")).join(groups[extra].max().add_suffix("_max"))
    g = (
        geometry[geometry.subset == "normal"]
        .groupby(dims, sort=False)[
            [
                "k_med",
                "k_mean",
                "near_med",
                "far_med",
                "grid_far_med",
                "none20",
                "reaches90",
                "outside20",
                "typical",
            ]
        ]
        .mean()
    )
    return table.reset_index().merge(g.reset_index(), on=dims, validate="many_to_one")


def compare_plan():
    def repeated(n, family="nested"):
        return [Bank(family, n, seed) for seed in G["seeds"]]

    # Averaging the paired difference over seeds keeps a repeated query as one observation.
    for b in [FULL, OLD, OLD_FIXED]:
        for baseline in [K32, K8, TYP, BLIND]:
            yield b.family + "_D20_vs_" + name(baseline), [(b, MAIN, b, baseline)]
    for rule in [K32, MAIN, K8]:
        yield "old512_refit_minus_fixed_" + name(rule), [(OLD, rule, OLD_FIXED, rule)]
    for n in G["sizes"]:
        reps = repeated(n)
        for baseline in [K32, K8, TYP, BLIND]:
            yield f"n{n}_D20_vs_" + name(baseline), [(b, MAIN, b, baseline) for b in reps]
        for rule in (K32, MAIN):
            yield f"n{n}_" + name(rule) + "_vs_full32", [(b, rule, FULL, K32) for b in reps]
        if n in G["refit"]:
            for rule in (K32, MAIN):
                yield (
                    f"n{n}_refit_vs_fixed_" + name(rule),
                    [(p, rule, b, rule) for p, b in zip(repeated(n, "refit"), reps, strict=True)],
                )
            refitted = repeated(n, "refit")
            for baseline in (K32, K8, TYP):
                yield f"n{n}_refit_D20_vs_" + name(baseline), [(p, MAIN, p, baseline) for p in refitted]
            yield f"n{n}_refit_D20_vs_full32", [(p, MAIN, FULL, K32) for p in refitted]
        for r in (K32, MAIN):
            yield (
                f"n{n}_uniform_vs_random_" + name(r),
                [(extra.Supplement("uniform", n, b.seed), r, b, r) for b in reps],
            )
        yield (
            f"n{n}_uniform_D20_vs_full32",
            [(extra.Supplement("uniform", n, b.seed), MAIN, FULL, K32) for b in reps],
        )
    for gap in [*extra.OPT["fine_exclusions"], *G["exclusions"]]:
        bank = extra.Supplement("fine", 2334) if gap in extra.OPT["fine_exclusions"] else FULL
        r = Rule("nearest", 32, gap=gap)
        yield f"gap{gap}_D20_vs_K32", [(bank, Rule("adaptive", s.MAIN, gap=gap), bank, r)]
        yield f"gap{gap}_vs_full", [(bank, r, FULL, K32)]
        yield (
            f"gap{gap}_vs_random",
            [(bank, r, bank, Rule("random_drop", 32, gap=gap, rep=seed)) for seed in G["placebo_seeds"]],
        )
    for offset in G["angle_biases"]:
        yield (
            f"bias{offset}_vs_full",
            [
                (FULL, Rule("nearest", 32, bias=sign), FULL, K32)
                for sign in ([offset, -offset] if offset != 180 else [offset])
            ],
        )
    yield "full_vs_blind", [(FULL, K32, FULL, BLIND)]
    yield "full_vs_shuffle", [(FULL, K32, FULL, Rule("shuffle", 32, rep=seed)) for seed in G["shuffle_seeds"]]


def paired(df, keep, panel):
    """Hold flags and thresholds fixed. Resample the same parent scenes for all rows."""
    plan = {
        label: [(key(left, x), key(right, y)) for left, x, right, y in pairs]
        for label, pairs in compare_plan()
    }
    scenes = np.unique(panel["normal"]["scene"])
    check(len(scenes) == 93, "scenes")
    rng = np.random.default_rng(E["bootstrap"]["seed"])
    w = rng.multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=E["bootstrap"]["repeats"]
    ).astype(float)
    cols = [*GROUPS, "normal", "external", "unseen_correct"]
    output = []
    for mode in ["fixed", "equal"]:
        rows = df.loc[df["mode"] == mode].set_index("id")
        fired = {u: (v > rows.at[u, "cut"]).astype(np.int8) for u, v in keep.items()}
        diffs = []
        expected = []
        for pairs in plan.values():
            diffs.append(np.mean([fired[one] - fired[two] for one, two in pairs], axis=0))
            expected.append(
                np.array(
                    [
                        rows.loc[one, cols].values.astype(float) - rows.loc[two, cols].values.astype(float)
                        for one, two in pairs
                    ]
                )
            )
        groups = {}
        start = 0
        for tag in TAGS:
            n = len(panel[tag]["ids"])
            end = start + n
            if tag in ["normal", "external", *TESTS]:
                sample = np.column_stack([d[start:end] for d in diffs])
                labels = panel[tag]["scene"]
                for t in [tag, "unseen_correct"] if tag == "external" else [tag]:
                    valid = (
                        panel[tag]["label"] == panel[tag]["pred"]
                        if t == "unseen_correct"
                        else np.ones(n, bool)
                    )
                    ids = np.searchsorted(scenes, labels[valid])
                    check(np.array_equal(scenes[ids], labels[valid]), "unexpected scene")
                    per = np.zeros((len(scenes), len(plan)))
                    np.add.at(per, ids, sample[valid])
                    den = w @ np.bincount(ids, minlength=len(scenes))
                    num = w @ per
                    res = np.divide(num, den[:, None], out=np.full_like(num, np.nan), where=den[:, None] > 0)
                    groups[t] = 100 * np.vstack([sample[valid].mean(0), res])
            start = end
        for i, g in enumerate(cols):
            delta = np.mean([groups[t] for t in GROUPS.get(g, [g])], axis=0)
            ci = np.nanpercentile(delta[1:], [2.5, 97.5], axis=0)
            for j, label in enumerate(plan):
                check(abs(expected[j][:, i].mean() - delta[0, j]) < 1e-9, "paired mean")
                output.append(
                    dict(
                        contrast=label,
                        mode=mode,
                        metric=g,
                        delta=delta[0, j],
                        lo=ci[0, j],
                        hi=ci[1, j],
                        valid=int(np.isfinite(delta[1:, j]).sum()),
                        repeats=len(expected[j]),
                        minimum=expected[j][:, i].min(),
                        maximum=expected[j][:, i].max(),
                    )
                )
    return pd.DataFrame(output)


def tolerance(df):
    """A descriptive joint check of four endpoints, never used to choose a detector."""
    metrics = ["direct", "edge", "vgg", "vit"]
    same = df[(df["mode"] == "equal") & (df.gap == 0) & (df.bias == 0)]
    base = same[same.id == key(FULL, K32)][metrics].iloc[0]
    limit = E["acceptable_drop_points"]
    fields = ["family", "n", "rule"]
    results = []
    for spec, chunk in same.groupby(fields, sort=False):
        diff = chunk[metrics] - base
        passed = diff >= -limit
        mean = diff.mean()
        results.append(
            dict(zip(fields, spec, strict=True))
            | dict(
                repeats=len(chunk),
                budget=limit,
                all_four=int(passed.all(axis=1).sum()),
                mean_all=bool((mean >= -limit).all()),
                **{m: float(mean[m]) for m in metrics},
                **{m + "_pass": int(passed[m].sum()) for m in metrics},
            )
        )
    return pd.DataFrame(results)


def shift(meta):
    """Post-run diagnostics only. Use the original K32 calibration unchanged when the field of view changes."""
    lock = f.lock()
    lock["limits"].update(extra.lock()["limits"])
    obs = verified_bank(FULL, meta)
    reference = f.get("train")
    query = f.get("normal")
    same = query["pred"][:, None] == reference["label"][None, :]
    distances = s.exact_delta(query["az"][:, None], reference["az"][None, :])
    threshold = lock["limits"][key(FULL, K32)][0]
    normal_size = len(query["pred"])
    base = obs[K32.key][:normal_size, 0]
    results = []
    fine = extra.Supplement("fine", 2334)
    obs.update(verified_bank(fine, meta))
    for r in [*FULL.rules(), *fine.rules()]:
        if name(r) not in ("K32", "Random", "Shuffle", "All"):
            continue
        removed = ((distances < r.gap) & same).sum(1)
        cfg = key(fine if r.gap in extra.OPT["fine_exclusions"] else FULL, r)
        values = obs[r.key][:normal_size]
        case = lock["limits"][cfg][0]
        results.append(
            dict(
                id=cfg,
                rule=name(r),
                gap=r.gap,
                bias=r.bias,
                offset=abs(r.bias),
                rep=r.rep,
                removed_mean=removed.mean(),
                removed_pct=100 * (removed / same.sum(1)).mean(),
                same_angle=100 * (values[:, 2] == 0).mean(),
                within_5=100 * (values[:, 2] < 5).mean(),
                within_10=100 * (values[:, 2] < 10).mean(),
                score_median=np.median(values[:, 0]),
                increase=100 * (values[:, 0] > base).mean(),
                threshold=case,
                original=threshold,
                normal_fp=int((values[:, 0] > case).sum()),
                old_fp=int((values[:, 0] > threshold).sum()),
                old_fpr=100 * (values[:, 0] > threshold).mean(),
            )
        )
    return pd.DataFrame(results)


def output_files(verify):
    df, detail, coverage, keep, panel, meta = collect()
    means = aggregate(df, coverage)
    intervals = paired(df, keep, panel)
    limits = tolerance(df)
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, table in dict(
        summary=df,
        detail=detail,
        coverage=coverage,
        averages=means,
        paired=intervals,
        limits=limits,
        shift=shift(meta),
    ).items():
        path = DEST / (name + ".csv")
        data = table.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")
        if verify:
            check(path.read_bytes() == data, name)
        else:
            path.write_bytes(data)
        files[path.name] = {"rows": len(table), "sha": digest(path)}
    report = dict(
        statistics=digest(Path(__file__)),
        freeze=meta["freeze"],
        source=digest(OUT / "scored.json"),
        supplement=digest(extra.STAMP),
        extra_freeze=digest(extra.FROZEN),
        files=files,
        tests=meta["tests"],
        inputs=sum(meta["sizes"]),
        scenes=len(set(panel["normal"]["scene"])),
        configurations=df.id.nunique(),
        thresholds=MODES,
        grouping=GROUPS,
        bootstrap=E["bootstrap"],
    )
    if verify:
        check(read(DEST / "audit.json") == report, "audit")
    else:
        write(DEST / "audit.json", report)
    print(
        "Verified" if verify else "Exported",
        report["configurations"],
        "settings,",
        {k: v["rows"] for k, v in files.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="比对本地 CSV 和统计摘要，不改写数据")
    options = parser.parse_args()
    with threadpool_limits(1, user_api="blas"):
        output_files(options.check)
