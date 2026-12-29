"""按 r071 的固定分母追加历史对照，独立核验并生成网页所需的数据。"""

from __future__ import annotations

import argparse
from math import ceil, floor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import legacy071 as l
from legacy071 import a, z, check, digest, read, write, SEED, OUT, LOCK, NAMES, SMALL, FULL

TESTS = [*a.DIRECT, *sum(a.TRANSFER.values(), []), *a.STORAGE]
CONTROLS = [*a.CONTROLS, "mistakes", "unseen_correct"]
LABELS = dict(
    csrd="CSRD",
    aspect="方位子空间 · Top-1",
    aspect_soft="方位子空间 · 加权",
    csrd_512="CSRD · 512",
    aspect_512="方位子空间 · Top-1 · 512",
    aspect_soft_512="方位子空间 · 加权 · 512",
)
FOCUS = ("proj", "md", *NAMES)
REPORT = OUT / "results"
SAVED = REPORT / "audit.json"
SELF = l.HERE / "legacy_metrics071.py"
REPLAY = OUT / "replay.json"
GROUPS = {"direct8": a.DIRECT, "direct6": a.DIRECT[:6], "boundary": a.DIRECT[-2:], **a.TRANSFER}
RULES = {"k": "15° 5%", "k1": "15° 1%", "source": "17° 5%", "equal": "经验 5%", "empirical1": "经验 1%"}


def signed(panel):
    lock = l.frozen()
    replay = read(REPLAY)
    check(
        replay["source"] == digest(l.HERE / "legacy_replay071.py") and replay["gallery"] == digest(LOCK),
        "replay",
    )
    obs = {}
    for t, p in panel.items():
        check(digest(l.path(t)) == replay["observations"][t], t)
        obs[t] = l.load_group(t, p)
        if t not in ("external", "cal", "cal17"):
            i = a.paired(p, panel["normal"])
            np.testing.assert_array_equal(obs[t]["az"], obs["normal"]["az"][i])
    check(len(panel) == len(obs) == 31 and set(panel) == {"cal", "cal17", *a.CONTROLS, *TESTS}, "groups")
    return lock, replay, obs


def controls(panel, obs):
    clean = panel["normal"]
    ext = panel["external"]
    return {
        **{k: obs[k] for k in a.CONTROLS},
        "mistakes": {m: obs["normal"][m][clean["pred"] != clean["label"]] for m in NAMES},
        "unseen_correct": {m: obs["external"][m][ext["pred"] == ext["label"]] for m in NAMES},
    }


def thresholds(m, lock, obs):
    regular = {s: v[m] for s, v in lock["limits"].items() if m in v}
    check(set(regular) == ({"k", "k1", "source"} if m in SMALL else {"k", "k1"}), "applicable cutoffs")
    for s, t in regular.items():
        tag = "cal17" if s == "source" else "cal"
        x = obs[tag][m]
        alpha = a.E["secondary_fpr" if s == "k1" else "fpr"]
        j = len(x) - floor((len(x) + 1) * alpha)
        check(t == np.partition(x, j)[j], (s, m, "cutoff rank"))
    ordinary = obs["normal"][m]
    for r, alpha in (("equal", a.E["fpr"]), ("empirical1", a.E["secondary_fpr"])):
        regular[r] = float(np.sort(ordinary)[-1 - int(len(ordinary) * alpha)])
    return regular


def result(score, ordinary, matched, limit, scenes):
    n = len(score)
    border = float(np.sort(score)[-ceil(0.95 * n)])
    entries = {k: int((score > t).sum()) for k, t in limit.items()}
    start = {k: [int((matched > t).sum()), int(((matched <= t) & (score > t)).sum())] for k, t in limit.items()}
    return dict(
        auc=round(float(100 * a.auc(score, ordinary)), 8),
        **entries,
        start=start,
        fp95=int((ordinary >= border).sum()),
        tp95=int((score >= border).sum()),
        cut95=border,
        scenes=int(len(np.unique(scenes))),
    )


def matched_sources(m, cut, panel, obs):
    pairs, stored = {}, {}

    def alarm(tag):
        return obs[tag][m] > cut

    for src, tags in a.TRANSFER.items():
        pairs[src] = {}
        for direct, tag in zip(a.DIRECT[:6], tags, strict=True):
            common, i, j = np.intersect1d(panel[direct]["ids"], panel[tag]["ids"], return_indices=True)
            check(len(common) > 0, "common inputs")
            u, v = alarm(direct)[i], alarm(tag)[j]
            pairs[src][direct] = [
                len(common),
                int(u.sum()),
                int(v.sum()),
                int((u & ~v).sum()),
                int((~u & v).sum()),
            ]
    for tag in a.STORAGE:
        orig = tag.split("__")[1]
        base = panel[orig]["ids"]
        by_id = {idx: i for i, idx in enumerate(base)}
        j = np.array([by_id[idx] for idx in panel[tag]["ids"]])
        check(np.array_equal(base[j], panel[tag]["ids"]), tag)
        stored[orig] = dict(
            n=len(base),
            retained=len(j),
            raw=float(alarm(orig)[j].mean() * 100),
            quantized=float(alarm(tag).mean() * 100),
        )
    return pairs, stored


def assemble(panel):
    lock, replay, obs = signed(panel)
    all_controls = controls(panel, obs)
    size = {t: len(panel[t]["ids"]) for t in TESTS}
    size.update({t: len(p["csrd"]) for t, p in all_controls.items()})
    methods, pairs, storage = {}, {}, {}
    for m in NAMES:
        ordinary = obs["normal"][m]
        cuts = thresholds(m, lock, obs)
        cc = {t: {k: int((p[m] > v).sum()) for k, v in cuts.items()} for t, p in all_controls.items()}
        tests = {
            t: result(
                obs[t][m], ordinary, ordinary[a.paired(panel[t], panel["normal"])], cuts, panel[t]["scene"]
            )
            for t in TESTS
        }
        methods[m] = dict(name=LABELS[m], cut=cuts, controls=cc, tests=tests)
        pairs[m], storage[m] = matched_sources(m, cuts["k"], panel, obs)
    return dict(
        methods=methods,
        pairs=pairs,
        storage=storage,
        counts=size,
        coverage=replay["coverage"],
        overlap=lock["fit"]["old_source_overlap"],
    ), obs


def validate(data, obs, panel):
    ctrl = controls(panel, obs)
    counts, auc_n, checks = 0, 0, 0
    for m, row in data["methods"].items():
        ordinary = obs["normal"][m]
        for tag, p in ctrl.items():
            for rule, t in row["cut"].items():
                n = len(p[m])
                check(n == data["counts"][tag], "denominator")
                check(
                    row["controls"][tag][rule] == n - int(np.searchsorted(np.sort(p[m]), t, side="right")),
                    (m, tag, rule),
                )
                counts += 1
        for tag, q in row["tests"].items():
            score = obs[tag][m]
            index = {k: v for k, v in zip(panel["normal"]["ids"], ordinary, strict=True)}
            clean = np.asarray([index[k] for k in panel[tag]["ids"]])
            n = len(score)
            labels = np.r_[np.ones(n), np.zeros(len(ordinary))]
            values = np.r_[score, ordinary]
            fpr, tpr, _ = roc_curve(labels, values, drop_intermediate=False)
            check(abs(q["auc"] - 100 * roc_auc_score(labels, values)) < 1e-8, (m, tag, "auc"))
            auc_n += 1
            j = np.where(tpr >= 0.95)[0][0]
            check(q["fp95"] == round(fpr[j] * len(ordinary)) and q["tp95"] == round(tpr[j] * n), (m, tag, "95"))
            for s, alpha in (("equal", a.E["fpr"]), ("empirical1", a.E["secondary_fpr"])):
                check(q[s] == round(tpr[fpr <= alpha].max() * n), (m, tag, s))
            checks += 4
            for rule, t in row["cut"].items():
                check(q[rule] == n - int(np.searchsorted(np.sort(score), t, side="right")), (tag, m, rule))
                before = sum(float(v) > t for v in clean)
                added = sum(float(u) <= t < float(v) for u, v in zip(clean, score, strict=True))
                check(q["start"][rule] == [before, added], (tag, m, rule, "new alerts"))
                counts += 3
        for src, tags in a.TRANSFER.items():
            for tag in tags:
                base = tag.split("__")[1]
                matches = []
                for key in (base, tag):
                    matches.append(dict(zip(panel[key]["ids"], obs[key][m] > row["cut"]["k"], strict=True)))
                i, j = matches
                common = i.keys() & j.keys()
                b = np.array([(i[k], j[k]) for k in common])
                expected = [
                    len(common),
                    *b.sum(0).tolist(),
                    int((b[:, 0] > b[:, 1]).sum()),
                    int((b[:, 1] > b[:, 0]).sum()),
                ]
                check(data["pairs"][m][src][base] == expected, (m, tag, "paired"))
                counts += 5
        for t in a.STORAGE:
            orig = t.split("__")[1]
            matched = np.isin(panel[orig]["ids"], panel[t]["ids"])
            r = data["storage"][m][orig]
            check(r["retained"] == matched.sum() and r["n"] == len(matched), "retained")
            np.testing.assert_allclose(
                [r["raw"], r["quantized"]],
                [
                    100 * (obs[orig][m][matched] > row["cut"]["k"]).mean(),
                    100 * row["tests"][t]["k"] / r["retained"],
                ],
            )
            counts += 4
    return dict(
        checked_counts=counts,
        checked_auc=auc_n,
        checked_roc=checks,
        checked_cutoffs=sum(
            len([r for r in v["cut"] if r in ("k", "k1", "source")]) for v in data["methods"].values()
        ),
    )


def focus(panel, obs, data):
    base = a.thresholds(SEED, panel["normal"])
    scores = {t: {m: (obs[t] if m in NAMES else panel[t])[m] for m in FOCUS} for t in [*a.CONTROLS, *TESTS]}
    limits = {}
    for m in FOCUS:
        if m in NAMES:
            limits[m] = data["methods"][m]["cut"]
        else:
            normal = scores["normal"][m]
            limits[m] = dict(
                k=base["fixed"][m],
                k1=base["strict"][m],
                source=base["source"][m],
                equal=base["same_fp"][m],
                empirical1=float(np.sort(normal)[-1 - int(len(normal) * a.E["secondary_fpr"])]),
            )
    return scores, limits


def differences(panel, scores, limits):
    """Paired differences by parent scene. Fixed thresholds, no re-fitting on resamples."""
    spec = a.E["uncertainty"]
    scenes = np.unique(panel["normal"]["scene"])
    rng = np.random.default_rng(spec["seed"])
    weights = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=spec["repeats"]).astype(
        float
    )
    output = []
    pairs = [
        ("proj", "md"),
        *((m, "md") for m in NAMES),
        ("aspect", "csrd"),
        ("aspect_soft", "aspect"),
        *zip(SMALL, FULL, strict=True),
    ]
    for rule in ("k", "equal"):
        groups = {}
        for t in [*a.CONTROLS, *a.DIRECT, *sum(a.TRANSFER.values(), [])]:
            v = scores[t]
            idx = np.searchsorted(scenes, panel[t]["scene"])
            check(np.array_equal(scenes[idx], panel[t]["scene"]), t)
            fired = np.column_stack([v[m] > limits[m][rule] for m in FOCUS])
            by_scene = np.zeros((len(scenes), len(FOCUS)))
            np.add.at(by_scene, idx, fired.astype(float))
            den = weights @ np.bincount(idx, minlength=len(scenes))
            num = weights @ by_scene
            means = np.divide(num, den[:, None], out=np.full_like(num, np.nan), where=den[:, None] > 0)
            groups[t] = np.vstack([fired.mean(0), means])
        for g, keys in {**GROUPS, "normal": ["normal"], "external": ["external"]}.items():
            values = np.mean([groups[t] for t in keys], axis=0)
            for m, baseline in pairs:
                delta = 100 * (values[:, FOCUS.index(m)] - values[:, FOCUS.index(baseline)])
                lo, hi = np.nanpercentile(delta[1:], [2.5, 97.5])
                output.append(
                    dict(
                        method=m,
                        baseline=baseline,
                        rule=rule,
                        group=g,
                        delta=float(delta[0]),
                        lo=float(lo),
                        hi=float(hi),
                        valid=int(np.isfinite(delta[1:]).sum()),
                    )
                )
    return output


def export(scores, limits, panel, intervals):
    summary, detail, controls = [], [], []
    for m in FOCUS:
        normal = scores["normal"][m]
        auc = {t: 100 * a.auc(scores[t][m], normal) for t in TESTS}
        ext = panel["external"]
        for rule, cut in limits[m].items():
            hits = {t: int((vals[m] > cut).sum()) for t, vals in scores.items()}
            rates = {t: 100 * hits[t] / len(scores[t][m]) for t in scores}
            key = dict(method=m, rule=rule, calibration=RULES[rule], cut=cut)
            h = {g: float(np.mean([rates[t] for t in tags])) for g, tags in GROUPS.items()}
            area = {"auc_" + g: float(np.mean([auc[t] for t in tags])) for g, tags in GROUPS.items()}
            summary.append(
                dict(
                    **key,
                    **h,
                    **area,
                    normal_fp=hits["normal"],
                    external_fp=hits["external"],
                    **{k: rates[k] for k in a.CONTROLS},
                )
            )
            for t in TESTS:
                detail.append(
                    dict(
                        **key,
                        tag=t,
                        n=len(scores[t][m]),
                        hits=hits[t],
                        miss=len(scores[t][m]) - hits[t],
                        tpr=rates[t],
                        auc=auc[t],
                        normal_fpr=rates["normal"],
                    )
                )
            other = {
                "mistakes": normal[panel["normal"]["pred"] != panel["normal"]["label"]],
                "unseen_correct": scores["external"][m][ext["pred"] == ext["label"]],
            }
            for t, val in {**{k: scores[k][m] for k in a.CONTROLS}, **other}.items():
                controls.append(
                    dict(
                        **key, tag=t, n=len(val), fp=int((val > cut).sum()), fpr=float(100 * (val > cut).mean())
                    )
                )
    REPORT.mkdir(exist_ok=True, parents=True)
    files = {}
    for k, rows in [
        ("summary", summary),
        ("detail", detail),
        ("controls", controls),
        ("paired_intervals", intervals),
    ]:
        frame = pd.DataFrame(rows)
        if k == "summary":
            print(
                frame.loc[frame.rule == "k", ["method", *GROUPS, "auc_direct8", "normal", "external"]]
                .round(2)
                .to_string(index=False)
            )
        path = REPORT / (k + ".csv")
        frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")
        files[path.name] = digest(path)
    return files


def verify_report():
    rec = read(SAVED)
    check(
        rec["program"] == digest(SELF) and rec["freeze"] == digest(LOCK) and rec["replay"] == digest(REPLAY),
        "legacy inputs",
    )
    for key, val in rec["files"].items():
        check(digest(REPORT / key) == val, key)
    return rec


def extend(data, panel):
    """Retain the 32 signed r071 scores. Add only audited rows to each web view."""
    rec = verify_report()
    more, obs = assemble(panel)
    check(data["counts"] == more["counts"], "changed denominators")
    check(not set(data["names"]) & set(NAMES), "score name conflict")
    check(validate(more, obs, panel) == rec["checks"], "legacy checks")
    for part in ("methods", "pairs", "storage"):
        data[part].update(more[part])
    data["names"] = [*data["names"], *NAMES]
    data["legacy"] = dict(
        full=FULL, small=SMALL, coverage=more["coverage"], overlap=more["overlap"], checks=rec["checks"]
    )
    groups = [r["tag"] for r in data["sample"]["rows"]]
    ids = sorted(set.intersection(*(set(panel[t]["ids"]) for t in groups)))
    check(len(ids) == data["sample"]["n"], "example count")
    for item in data["sample"]["rows"]:
        t = item["tag"]
        (j,) = np.flatnonzero(panel[t]["ids"] == ids[0])
        item["historical"] = {k: float(obs[t][k][j]) for k in NAMES}
    summary = pd.read_csv(REPORT / "summary.csv", encoding="utf-8-sig").set_index(["method", "rule"])
    for key in FOCUS:
        row = data["methods"][key]
        for mode in row["cut"]:
            ref = summary.loc[(key, mode)]
            for name, keys in GROUPS.items():
                tpr = 100 * np.mean([row["tests"][t][mode] / data["counts"][t] for t in keys])
                auc = np.mean([row["tests"][t]["auc"] for t in keys])
                np.testing.assert_allclose([tpr, auc], [ref[name], ref["auc_" + name]], atol=1e-8, rtol=0)
            for t in a.CONTROLS:
                check(abs(100 * row["controls"][t][mode] / data["counts"][t] - ref[t]) < 1e-8, (key, t, mode))
    data["legacy"]["intervals"] = [
        x for x in rec["intervals"] if x["baseline"] == "md" and x["method"] == "aspect"
    ]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    panel = a.available(SEED, False)
    results, obs = assemble(panel)
    checks = validate(results, obs, panel)
    scores, limits = focus(panel, obs, results)
    intervals = differences(panel, scores, limits)
    record = dict(
        program=digest(SELF), freeze=digest(LOCK), replay=digest(REPLAY), checks=checks, intervals=intervals
    )
    if args.check:
        current = verify_report()
        for k, v in record.items():
            check(current[k] == v, k)
    else:
        files = export(scores, limits, panel, intervals)
        write(SAVED, dict(**record, files=files, at=l.stamp()))
        verify_report()
    print(checks)


if __name__ == "__main__":
    z.setup(SEED)
    main()
