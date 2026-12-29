"""Re-evaluate stored decisions, matches, calibration ranks and scores independently."""

import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import analyze071 as a
from base071 import (
    T,
    E,
    P,
    DEV,
    HERE,
    OUT,
    check,
    read,
    write,
    digest,
    setup,
    checked_model,
    hash_array,
    paced,
)
from score071 import CFG
from stages071 import prepared, input_for, load_result, ensure_frozen
from advdetect.detectors.proposed.jad import JADDetector


def labels_and_cutoffs(panels):
    ticks = []
    for seed, packs in panels.items():
        meta = read(OUT / str(seed) / "thresholds.json")
        for tag in ("cal", "cal17"):
            pt = packs[tag]
            for label, alpha in (("main", E["fpr"]), ("strict", E["secondary_fpr"])):
                k = len(pt["ids"]) - int(np.floor((len(pt["ids"]) + 1) * alpha))
                for m in meta["names"]:
                    val = np.partition(pt[m], k)[k]
                    check(val == meta["limits"][f"{tag}_{label}"][m], (m, tag, k, val))
                    ticks.append((seed, tag, label, m, int((pt[m] > val).sum())))
        for k, p in packs.items():
            check(np.all(p["pred"] == p["z"].argmax(1)), k)
            check(np.allclose(p["gap"], -np.diff(np.sort(p["z"])[:, -2:]).ravel(), atol=1e-5), k)
            if seed != a.SEEDS[0]:
                other = panels[a.SEEDS[0]][k]
                for key in (
                    "scene",
                    "ids",
                    "label",
                    "pred",
                    *a.REFS,
                    "swap",
                    "swap_all",
                    "cancel_a",
                    "interact_raw",
                    "conflict_fixed",
                    "invariant_random",
                    "proj_uniform",
                ):
                    check(np.array_equal(p[key], other[key]), ("different stable control", k, key))
    return len(ticks)


def numerical_detail(panels):
    frame = pd.read_csv(a.REPORT / "detail.csv", float_precision="round_trip")
    counts = 0
    auc_count = 0
    for (seed, tag, rule), parts in frame.groupby(["seed", "group", "rule"]):
        packs = panels[seed]
        if tag in ("mistakes", "correct", "unseen_correct", "unseen_wrong"):
            source = packs["external" if tag.startswith("unseen") else "normal"]
            match = source["pred"] == source["label"]
            keep = match if "correct" in tag else ~match
        else:
            source = packs[tag]
            keep = np.ones(len(source["ids"]), bool)
        known = read(OUT / str(seed) / "thresholds.json")["limits"]
        for k in parts.itertuples():
            v = source[k.method][keep]
            clean = packs["normal"][k.method]
            if rule == "same_fp":
                thresh = np.sort(clean)[::-1][int(E["fpr"] * len(clean))]
            else:
                ref = dict(source="cal17_main", fixed="cal_main", strict="cal_strict")[rule]
                thresh = known[ref][k.method]
            check(np.isclose(k.threshold, thresh, rtol=1e-10, atol=1e-11), k.method)
            check(len(v) == k.n and np.count_nonzero(v > thresh) == k.k, (tag, k))
            if k.n:
                check(abs(k.rate - k.k / k.n) < 1e-10, "rate")
            counts += 1
            if rule == "fixed" and k.role in ("direct", "transfer", "storage"):
                truth = np.r_[np.ones(len(v)), np.zeros(len(clean))]
                diff = roc_auc_score(truth, np.r_[v, clean]) - k.auroc
                check(abs(diff) < 1e-10, "AUROC")
                auc_count += 1
    return dict(checked_counts=counts, checked_auc=auc_count)


def verify_subgroups(records, cuts):
    groups = pd.read_csv(a.REPORT / "paired_predictions.csv")
    check(len(groups) == 96, "paired predictions")
    cut = pd.Series(-records["cal"]["gap"]).quantile([0.25, 0.5, 0.75]).values
    for entry in groups.itertuples():
        m, tag = entry.method, entry.group
        left, right = records[tag], records[entry.source + "__" + tag]

        def panel(data):
            return pd.DataFrame(
                {
                    "hit": data[m] > cuts[m],
                    "label": data["pred"],
                    "gap": -data["gap"],
                    "scene": data["scene"],
                },
                index=data["ids"],
            )

        t = panel(left).join(panel(right), how="inner", lsuffix="_a", rsuffix="_b")
        if entry.subset in ("both", "same_class"):
            t = t[t.label_a == t.label_b]
        if entry.subset in ("both", "same_quartile"):
            borders = [-np.inf, *cut, np.inf]
            t = t[pd.cut(t.gap_a, borders) == pd.cut(t.gap_b, borders)]
        check(len(t) == entry.n and t.scene_a.nunique() == entry.scenes, entry)
        check(t.hit_a.sum() == entry.direct and t.hit_b.sum() == entry.transferred, entry)
        check((t.hit_a & ~t.hit_b).sum() == entry.direct_only, entry)
        check((t.hit_b & ~t.hit_a).sum() == entry.transfer_only, entry)
        np.testing.assert_allclose([entry.q1, entry.q2, entry.q3], cut)
    return len(groups)


def outcome_summary(panels):
    details = pd.read_csv(a.REPORT / "detail.csv")
    wide = pd.read_csv(a.REPORT / "summary.csv")
    shift = pd.read_csv(a.REPORT / "source_match.csv")
    storage = pd.read_csv(a.REPORT / "storage.csv")
    signals = pd.read_csv(a.REPORT / "matched_features.csv")
    boot = pd.read_csv(a.REPORT / "intervals.csv")
    stable = pd.read_csv(a.REPORT / "stability.csv")
    calibration = pd.read_csv(a.REPORT / "cal_sensitivity.csv")
    first = a.SEEDS[0]
    frame = wide[wide.seed == first].set_index(["method", "rule"])
    stats = {}
    for rule in ("fixed", "strict", "source", "same_fp"):
        for method in a.ALL:
            tmp = details[(details.seed == first) & (details.method == method) & (details.rule == rule)]
            for name, tags in a.GROUPS.items():
                tp = tmp[tmp.group.isin(tags)]
                check(len(tp) == len(tags), (name, rule))
                value = np.mean(tp.k / tp.n)
                check(abs(frame.loc[(method, rule), name] - value) < 1e-10, name)
            if rule == "same_fp":
                check(frame.loc[(method, rule), "normal"] <= E["fpr"], method)
    fixed = read(OUT / str(first) / "thresholds.json")["limits"]["cal_main"]
    records = panels[first]
    stats["prediction_subgroups"] = verify_subgroups(records, fixed)
    for entry in shift.itertuples():
        q = entry.method
        left, right = records[entry.group], records[entry.source + "__" + entry.group]
        data = (
            pd.Series(left[q], index=left["ids"])
            .to_frame("a")
            .join(pd.Series(right[q], index=right["ids"]).rename("b"), how="inner")
        )
        check(
            len(data) == entry.n
            and (data.a > fixed[q]).sum() == entry.target
            and (data.b > fixed[q]).sum() == entry.transferred,
            "common pairs",
        )
    for (src, tag), rows in signals.groupby(["source", "group"]):
        x, y = records[tag], records[src + "__" + tag]
        common = set(x["ids"]) & set(y["ids"])
        check(len(rows) == 3 and common, "matched features")
        for entry in rows.itertuples():
            pack = {"normal": records["normal"], "direct": x, "transfer": y}[entry.kind]
            keep = np.array([i in common for i in pack["ids"]])
            check(entry.n == len(common) == keep.sum(), tag)
            for field in ("proj", "proj_raw", "proj_spread", "proj_rms", "md"):
                check(np.isclose(np.median(pack[field][keep]), getattr(entry, field)), field)
            check((pack["proj"][keep] > fixed["proj"]).sum() == entry.alarms, tag)
    for entry in storage.itertuples():
        raw, pix = records[entry.group], records["q8__" + entry.group]
        index = {v: i for i, v in enumerate(raw["ids"])}
        seen = np.array([index[v] for v in pix["ids"]])
        v = (raw[entry.method][seen] > fixed[entry.method]).mean()
        check(abs(v - entry.raw_retained) < 1e-10 and entry.retained == len(seen), entry)
    for k in boot.itertuples():
        lab = (k.method, k.rule)
        val = frame.loc[lab, k.group]
        if k.reference != "none":
            val -= frame.loc[(k.reference, k.rule), k.group]
        check(abs(k.value - val) < 1e-10 and k.lo <= k.hi, k)
    for k in calibration.itertuples():
        value = frame.loc[(k.method, k.rule), k.group]
        if k.reference != "none":
            value -= frame.loc[(k.reference, k.rule), k.group]
        check(abs(value - k.observed) < 1e-10 and k.lo <= k.median <= k.hi, ("sensitivity", k))
    for row in stable.itertuples():
        checks = []
        for i in a.SEEDS:
            cut = read(OUT / str(i) / "thresholds.json")["limits"]["cal_main"][row.method]
            checks.append((panels[i][row.group][row.method] > cut).mean())
        np.testing.assert_allclose(checks, [row.first, row.second, row.last])
    stats.update(
        summaries=len(wide),
        paired=len(shift),
        storage=len(storage),
        matched_signals=len(signals),
        intervals=len(boot),
        sensitivity=len(stable),
        calibration_rows=len(calibration),
    )
    return stats


def check_export(mode):
    """Recompute the empirical curve columns from all tied levels with sklearn."""
    from sklearn.metrics import roc_curve
    from report071 import NAMES, TAG
    from analyze071 import REPORT, SEEDS, ALL, available, DIRECT, GROUPS

    first = SEEDS[0]
    pack = available(first, mode == "直接八项")
    rows = (
        pd.read_csv(REPORT / (mode + "逐项.csv"), encoding="utf-8-sig")
        .set_index(["方法", "来源", "攻击条件"])
        .sort_index()
    )
    totals = pd.read_csv(REPORT / (mode + "汇总.csv"), encoding="utf-8-sig").set_index(
        ["方法", "来源与范围"]
    )
    pairs = [("ResNet18", "direct8", "ResNet18 八项")]
    if mode == "全部来源":
        pairs += [
            ("ResNet18", "direct6", "ResNet18 六项"),
            ("VGG19", "vgg19", "VGG19 六项"),
            ("ViT-Tiny", "vit_tiny_patch16", "ViT-Tiny 六项"),
        ]
    methods = set(NAMES[k] for k in ALL)
    check(len(rows) == len(methods) * (8 if mode == "直接八项" else 23), "group count")
    check(rows.index.is_unique and totals.index.is_unique, "duplicate")
    check(len(totals) == len(methods) * len(pairs), "aggregate group count")
    limit = a.thresholds(first, pack["normal"])
    for m in ALL:
        clean = pack["normal"][m]
        for tag in rows.loc[NAMES[m]].index:
            source, name = tag
            prefix = {
                "ResNet18": "",
                "ResNet18 取整后": "q8__",
                "VGG19": "vgg19__",
                "ViT-Tiny": "vit_tiny_patch16__",
            }[source]
            key = prefix + next(t for t in DIRECT if TAG[t] == name)
            val = pack[key][m]
            p = rows.loc[(NAMES[m], source, name)]
            for rule, percent in (("fixed", 5), ("strict", 1)):
                cut = limit[rule][m]
                hits = int((val > cut).sum())
                check(p[str(percent) + "%目标下检出数"] == hits and p["成功误判数"] == len(val), key)
                check(abs(p[str(percent) + "%目标下检出率(%)"] / 100 - hits / len(val)) < 5.1e-7, key)
                check(
                    abs(p[str(percent) + "%目标下误报率(%)"] / 100 - (clean > cut).mean()) < 5.1e-7, key
                )
            lookup = dict(zip(pack["normal"]["ids"], clean))
            orig = np.array([lookup[i] for i in pack[key]["ids"]]) > limit["fixed"][m]
            new = int(((val > limit["fixed"][m]) & ~orig).sum())
            check(p["本组底图原有误报数"] == orig.sum() and p["底图未报但受扰后报警数"] == new, key)
            if not orig.all():
                check(abs(p["底图未报警组的检出率(%)"] / 100 - new / (~orig).sum()) < 5.1e-7, key)
            y = np.r_[np.zeros(len(clean)), np.ones(len(val))]
            scores = np.r_[clean, val]
            f, t, _ = roc_curve(y, scores, drop_intermediate=False)
            np.testing.assert_allclose(
                [t[f <= 0.05].max(), t[f <= 0.01].max(), f[t >= 0.95].min(), roc_auc_score(y, scores)],
                p[["经验TPR@5%FPR(%)", "经验TPR@1%FPR(%)", "经验FPR@95%TPR(%)", "AUROC(%)"]].to_numpy(
                    float
                )
                / 100,
                atol=5.1e-7,
                rtol=0.0,
            )
        for src, g, label in pairs:
            sel = rows.loc[(NAMES[m], src)]
            tags = [TAG[x.split("__")[-1]] for x in GROUPS[g]]
            check(
                int(sel.loc[tags, "成功误判数"].sum()) == totals.loc[(NAMES[m], label), "成功误判次数"],
                label,
            )
            for col in (
                "AUROC(%)",
                "5%目标下检出率(%)",
                "1%目标下检出率(%)",
                "经验TPR@5%FPR(%)",
                "经验TPR@1%FPR(%)",
                "经验FPR@95%TPR(%)",
            ):
                check(
                    abs(sel.loc[tags, col].mean() - totals.loc[(NAMES[m], label), col]) <= 0.000101, col
                )
    return len(rows), len(totals)


def audit_controls(packs):
    from report071 import NAMES, TAG

    data = pd.read_csv(a.REPORT / "普通图误报.csv", encoding="utf-8-sig")
    check(not data.duplicated(["方法", "正常图类型", "子集"]).any(), "duplicate subset")
    methods = {NAMES[m]: m for m in a.ALL}
    tags = {TAG[g]: g for g in a.CONTROLS}
    normal = packs["normal"]
    cuts = a.thresholds(a.SEEDS[0], normal)["fixed"]
    for record in data.to_dict(orient="records"):
        tag = tags[record["正常图类型"]]
        subset = record["子集"]
        p = packs[tag]
        right = p["label"] == p["pred"]
        mask = {"全部": np.ones(len(right), bool), "分类正确": right, "分类错误": ~right}.get(subset)
        if subset == "变化前后都分对":
            mask = right & (normal["label"] == normal["pred"])
        elif mask is None:
            check(tag == "external", subset)
            mask = p["serial"] == subset
        key = methods[record["方法"]]
        n = int(mask.sum())
        k = int((p[key][mask] > cuts[key]).sum())
        check(record["图数"] == n and record["误报数"] == k, (tag, subset, key))
        check(abs(record["实测误报率(%)"] / 100 - k / n) < 5.1e-7, (tag, subset, key))
        if tag != "external":
            check(k == record["原普通图误报数"] + record["新增误报"] - record["不再误报"], key)
    return len(data)


def audit_stability_export(panels):
    from report071 import NAMES, TAG

    frame = pd.read_csv(a.REPORT / "三次训练对照.csv", encoding="utf-8-sig").set_index(["方法", "样本"])
    check(
        frame.index.is_unique and len(frame) == (len(a.MAIN) + 1) * len(E["seeds_sensitivity"]),
        "stability table",
    )
    for seed, panel in panels.items():
        cuts = a.thresholds(seed, panel["normal"])["fixed"]
        for m in a.MAIN + ["md"]:
            for name in E["seeds_sensitivity"]:
                data = panel[name][m]
                row = frame.loc[(NAMES[m], TAG[name])]
                hits = int(np.count_nonzero(data > cuts[m]))
                check(row["样本数"] == len(data) and row[f"{seed} 报警数"] == hits, (seed, m, name))
                check(abs(row[f"{seed} 比例(%)"] / 100 - hits / len(data)) < 5.1e-7, (seed, m, name))
                v = row[f"{seed} AUROC(%)"]
                if name in a.CONTROLS:
                    check(pd.isna(v) and row["指标"] == "误报率", m)
                else:
                    clean = panel["normal"][m]
                    au = roc_auc_score(
                        np.r_[np.ones(len(data)), np.zeros(len(clean))], np.r_[data, clean]
                    )
                    check(abs(v / 100 - au) < 5.1e-7 and row["指标"] == "检出率", (name, m))
    return len(frame)


def check_recovery(packs):
    meta = read(a.REPORT / "recovery.json")
    check(meta["reference"] == digest(OUT / "frozen.json"), "threshold signature")
    check(meta["output"] == digest(a.REPORT / "recovery.csv"), "recovery summary")
    stats = pd.read_csv(a.REPORT / "recovery.csv").set_index(["group", "subset"])
    cut = a.thresholds(a.SEEDS[0], packs["normal"])["fixed"]["proj"]
    tested = 0
    for tag in ["normal", *a.DIRECT, *[tags[1] for tags in a.TRANSFER.values()]]:
        f = OUT / "recovery_diagnostic" / (tag + ".npz")
        check(meta["files"][f.name] == digest(f), f.name)
        pack = packs[tag]
        with np.load(f, allow_pickle=False) as stored:
            q = dict(stored)
        check(np.array_equal(q["ids"], pack["ids"]), "replay rows")
        pred = q["predictions"]
        y = pack["label"][:, None]
        fixed = pack["pred"][:, None]
        check(pred.shape == (len(y), P["operations"]["proj"]["draws"]), "draws")
        hit = pack["proj"] > cut
        check(np.array_equal(q["hit"], hit), tag)
        changed = np.any(pred != fixed, axis=1)
        corrected = np.any(pred == y, axis=1)
        avg = q["avg_pred"] == y[:, 0]
        if tag != "normal":
            check(not np.any(corrected & ~changed), "corrected with no change")
        for name, sub in [
            ("all", np.ones(len(y), bool)),
            ("none_correct", ~corrected),
            ("some_correct", corrected),
            ("unchanged", ~changed),
            ("changed", changed),
            ("mean_correct", avg),
            ("mean_wrong", ~avg),
        ]:
            if not sub.any():
                check((tag, name) not in stats.index, tag)
                continue
            vals = stats.loc[(tag, name)]
            check(
                vals.n == sub.sum() and vals.k == hit[sub].sum() and vals.avg_correct == avg[sub].sum(),
                tag,
            )
            check(abs(vals.rate - hit[sub].mean()) < 1e-10, tag)
        tested += len(y)
    return tested


def verify():
    panels = {seed: a.available(seed, False) for seed in T["seeds"]}
    for seed in T["seeds"]:
        ensure_frozen(seed, evaluation=True)
    result = dict(
        thresholds=labels_and_cutoffs(panels), **numerical_detail(panels), **outcome_summary(panels)
    )
    result["direct_csv"] = check_export("直接八项")
    result["full_csv"] = check_export("全部来源")
    result["control_rows"] = audit_controls(panels[T["seeds"][0]])
    result["recovery_inputs"] = check_recovery(panels[T["seeds"][0]])
    result["stability_export"] = audit_stability_export(panels)
    result["reports"] = {f.name: digest(f) for f in sorted(a.REPORT.glob("*.csv"))}
    result["sign"] = {
        n: digest(HERE / n)
        for n in (
            "audit071.py",
            "analyze071.py",
            "report071.py",
            "recheck071.py",
            "detect071.py",
            "检测指标.md",
        )
    }
    print({k: v for k, v in result.items() if not isinstance(v, dict)})
    write(a.REPORT / "numeric_check.json", result)


@torch.no_grad()
def replay():
    from base057 import source
    from base071 import INFO
    from detect071 import detect_one

    seed = T["seeds"][0]
    limit = ensure_frozen(seed, evaluation=True)["limits"]["cal_main"]
    d = source()
    net = checked_model()
    det = prepared(net, seed)
    n = d.clean("normal")
    pace = d.Pace()
    test = CFG["validation"]
    rows, single, eligibility = [], [], []
    baseline = load_result(seed, "normal")
    jad = JADDetector(
        net,
        dict(
            jpeg_quality=P["baseline"]["quality"],
            first_layer="backbone.conv1",
            last_layer="backbone.layer4",
        ),
        DEV,
    )
    for tag in [*a.CONTROLS, *a.DIRECT, *sum(a.TRANSFER.values(), []), *a.STORAGE]:
        original_row = load_result(seed, tag)
        x, meta, _ = input_for(d, n, tag)
        ix = np.isin(meta["ids"], original_row["ids"])
        # Verify the whole denominator, including inputs that were excluded from scoring.
        prediction = []
        size = P["runtime"]["chunk"]
        for start in range(0, len(x), size):
            piece = x[start : start + size]
            with paced(pace):
                u = torch.from_numpy(np.ascontiguousarray(piece)).to(DEV)
                if len(piece) < P["runtime"]["chunk"]:
                    u = torch.cat((u, u[-1:].expand(P["runtime"]["chunk"] - len(piece), -1, -1, -1)))
                prediction.extend(net(u).argmax(1)[: len(piece)].cpu().tolist())
        observed = np.array(prediction)
        if tag in a.CONTROLS:
            keep = np.ones(len(observed), dtype=bool)
        else:
            ok = set(baseline["ids"][baseline["pred"] == baseline["label"]])
            keep = np.isin(meta["ids"], list(ok)) & meta["archived"] & (meta["label"] != observed)
            if tag in a.STORAGE:
                raw = load_result(seed, tag.split("__")[1])
                keep &= np.isin(meta["ids"], raw["ids"])
        check(
            np.array_equal(keep, ix) and np.array_equal(observed[keep], original_row["pred"]),
            ("all inputs", tag),
        )
        eligibility.append(dict(group=tag, inputs=len(observed), included=int(keep.sum())))
        target = a.path(seed, tag).with_suffix(".json")
        check(hash_array(x[ix]) == read(target)["pixels"], tag)
        count = min(len(original_row["ids"]), test["check_cases"])
        j = np.linspace(0, len(original_row["ids"]) - 1, count).astype(int)
        u = torch.from_numpy(x[ix][j]).to(DEV)
        with paced(pace):
            z, scores = det.measure(u, pace=pace)
            direct = jad.score(u)
        torch.testing.assert_close(scores["jad"], direct, rtol=0.0001, atol=1e-5)
        v = z.cpu().numpy()
        check(np.array_equal(v.argmax(1), original_row["pred"][j]), tag)
        dmax = {}
        for name, arr in scores.items():
            expected = original_row[name][j]
            value = arr.cpu().numpy()
            dmax[name] = float(np.max(abs(value - expected) / (1 + abs(expected))))
            np.testing.assert_allclose(
                value,
                expected,
                atol=test["tolerance"],
                rtol=test["relative"],
                err_msg=(tag, name).__str__(),
            )
        item = detect_one(x[ix][j[:1]], det, limit, pace)
        check(item["prediction"] == INFO["classes"][original_row["pred"][j[0]]], tag)
        for m in a.MAIN:
            ref = original_row[m][j[0]]
            got = item["detectors"][m]
            np.testing.assert_allclose(
                got["score"],
                ref,
                atol=test["tolerance"],
                rtol=test["relative"],
                err_msg=f"single {tag} {m}",
            )
            check(got["alarm"] == (ref > limit[m]), (tag, m, "single-image decision changed"))
        single.append(tag)
        best = max(dmax, key=dmax.get)
        rows.append(
            dict(
                group=tag,
                n=count,
                max_rel=dmax[best],
                column=best,
                max_logit=float(abs(v - original_row["z"][j]).max()),
            )
        )
        print(tag, count, best, dmax[best], flush=True)
    write(
        a.REPORT / "replayed.json",
        dict(
            rows=rows,
            checks=sum(e["n"] for e in rows),
            single_groups=single,
            single_decisions=len(single) * len(a.MAIN),
            eligibility=eligibility,
            total_inputs=sum(g["inputs"] for g in eligibility),
            verified_at=datetime.now().isoformat(timespec="seconds"),
            peak=pace.maximum,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    setup()
    if args.replay:
        replay()
    else:
        verify()
