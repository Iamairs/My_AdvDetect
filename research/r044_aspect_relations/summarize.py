"""Join the full 32-condition grid with audited historical results and normal-only panels."""

import numpy as np
import pandas as pd

from settings import DEST, MODELS, OPT, REF, TAGS, checked, require
from catalog import ASPECT, BASES, DEC15, FIVE, ITEMS, NULLS
from reports_io import GROUPS, check_run, joined, save

INDEX = ["model", "attack", "method"]
METRICS = ["tpr", "auc", "tpr5", "tpr_all", "auc_all"]
COUNTS = [
    "n",
    "pos",
    "tp",
    "wrong",
    "wrong_fp",
    "fp",
    "tp_five_only",
    "tp_method_only",
    "fp_five_only",
    "fp_method_only",
]
SOURCES = {
    "main": "本轮计算",
    "extra": "追加对照",
    "replay": "重算基线",
    "archive": "参考表",
    "dec": "版本复核",
}


def normalize(frame):
    df = frame.copy()
    for col in COUNTS:
        if col in df:
            df[col] = df[col].astype("Int64")
    return df


def merge_rows():
    q = joined("metrics")
    hist = pd.read_csv(checked(REF / "metrics.csv"))
    old = pd.read_csv(checked(REF / "方位子空间版本复核.csv"))
    pair = old[old.method != DEC15].set_index(INDEX)
    for k in ["n", "pos", "tp", "fp", "tpr", "fpr", "auc", "tpr5"]:
        np.testing.assert_allclose(
            hist.set_index(INDEX).loc[pair.index, k], pair[k], rtol=0, atol=1e-10
        )
    old = old[old.method == DEC15].drop(columns="scope").copy()
    old["group"] = old.attack.map(dict(zip(hist.attack, hist.group)))
    q["source"] = [
        (
            SOURCES["replay"]
            if k in BASES
            else (SOURCES["extra"] if ITEMS[k]["exploratory"] else SOURCES["main"])
        )
        for k in q.method
    ]
    df = pd.concat(
        [
            q,
            hist[~hist.method.isin(BASES)].assign(source=SOURCES["archive"]),
            old.assign(source=SOURCES["dec"]),
        ],
        ignore_index=True,
    )
    require(not df.duplicated(INDEX).any() and set(df.method) == set(ITEMS), "method grid")
    require(len(df) == len(MODELS) * len(TAGS) * len(ITEMS), "complete grid")
    require(set(df.model) == set(MODELS) and set(df.attack) == set(TAGS), "model x attack")
    for _, g in df.groupby(["model", "attack"]):
        require(
            g.pos.nunique() == 1 and g.n.nunique() == 1 and g.group.nunique() == 1, "denominators"
        )
        base = g[g.method == FIVE].iloc[0]
        other = g[g.method != DEC15]
        for field in ("tp", "fp"):
            diff = other[field + "_method_only"] - other[field + "_five_only"]
            require((other[field] == base[field] + diff).all(), "paired changes")
    require(df[df.method == FIVE].pos.sum() == OPT["total_success"], "positive counts")
    ext0 = pd.read_csv(checked(REF / "external.csv"))
    ext = pd.concat([joined("external"), ext0[~ext0.method.isin(BASES)]], ignore_index=True)
    require(
        not ext.duplicated(["model", "method"]).any() and (ext.n == OPT["external_n"]).all(),
        "external",
    )
    for frame in [df, ext]:
        frame.insert(1, "display", frame.method.map({k: v["display"] for k, v in ITEMS.items()}))
        frame.insert(2, "category", frame.method.map({k: v["category"] for k, v in ITEMS.items()}))
    return df, ext


def summary(df, ext):
    """Keep regular FPR on all 2,425 clean images, not the mean of the per-attack FPRs."""
    rows = []
    for model in ["macro", *MODELS]:
        a = df if model == "macro" else df[df.model == model]
        b = ext if model == "macro" else ext[ext.model == model]
        neg = a[a.attack == TAGS[0]].groupby("method")[["fpr", "fpr_wrong"]].mean()
        neg["external"] = b.groupby("method").fpr.mean()
        for key, tags in GROUPS.items():
            block = a[a.attack.isin(tags)]
            cell = block.groupby(["model", "method"])[METRICS].mean().groupby("method").mean()
            totals = block.groupby("method")[["pos", "tp"]].sum()
            g = cell.join(neg).join(totals).reset_index()
            g["model"], g["scope"] = model, key
            g["display"] = g.method.map({k: v["display"] for k, v in ITEMS.items()})
            g["category"] = g.method.map({k: v["category"] for k, v in ITEMS.items()})
            rows.append(g)
    return pd.concat(rows, ignore_index=True)[
        [
            "model",
            "method",
            "display",
            "category",
            "scope",
            *METRICS,
            "fpr",
            "fpr_wrong",
            "external",
            "pos",
            "tp",
        ]
    ]


def controls(data):
    out = []
    seeds = OPT["relations"]["permute_seeds"]
    for (model, scope), frame in data.groupby(["model", "scope"]):
        table = frame.set_index("method")
        for family, (primary, label, _) in NULLS.items():
            keys = [f"{family}_{s}" for s in seeds]
            for metric in ["tpr", "auc", "fpr", "fpr_wrong", "external"]:
                alt = table.loc[keys, metric]
                expected = table.loc[primary, metric]
                out.append(
                    dict(
                        model=model,
                        scope=scope,
                        method=primary,
                        control=family,
                        display=label,
                        metric=metric,
                        observed=expected,
                        control_mean=alt.mean(),
                        delta=expected - alt.mean(),
                        **{f"seed_{s}": v for s, v in zip(seeds, alt, strict=True)},
                    )
                )
    return pd.DataFrame(out)


def matrices(df, group):
    for metric in METRICS:
        rows = []
        for model in ["macro", *MODELS]:
            a = df if model == "macro" else df[df.model == model]
            g = group[group.model == model].pivot(index="method", columns="scope", values=metric)
            table = a.groupby(["method", "attack"])[metric].mean().unstack()[TAGS].join(g)
            table = table.join(
                group[(group.model == model) & (group.scope == "all")].set_index("method")[
                    ["display", "category", "fpr", "fpr_wrong", "external"]
                ]
            )
            rows.append(table.reindex(list(ITEMS)).reset_index().assign(model=model))
        save(
            pd.concat(rows, ignore_index=True)[
                [
                    "model",
                    "method",
                    "display",
                    "category",
                    *TAGS,
                    "four",
                    "eight",
                    "six",
                    "l2",
                    "all",
                    "fpr",
                    "fpr_wrong",
                    "external",
                ]
            ],
            "matrix_" + metric,
        )


def run():
    for name in MODELS:
        check_run(name)
    df, ext = merge_rows()
    save(pd.DataFrame(ITEMS.values()), "methods")
    save(normalize(df), "metrics")
    save(ext, "external")
    save(df[df.method == FIVE][["model", "attack", "group", "n", "pos", "wrong"]], "denominators")
    for item in ["calibration", "diagnostics", "vehicles"]:
        save(joined(item), item)
    save(
        df.groupby(["attack", "method", "display"], as_index=False)[
            [*METRICS, "fpr", "fpr_wrong", "fpr5"]
        ].mean(),
        "attack",
    )
    g = save(summary(df, ext), "group")
    score = g[g.scope == "all"]
    save(score[score.model == "macro"], "overall")
    save(score[score.model != "macro"], "model")
    save(controls(g), "controls")
    matrices(df, g)
    show = [
        *BASES,
        DEC15,
        *OPT["primary"],
        "curve_tangent",
        "curve_known",
        "curvature_logits",
        "curvature_peak",
        "curvature_mean",
        "curvature_focus",
        "first_late",
        "relative_late",
        "curvature_peak_out",
    ]
    print(
        len(df), "cells", len(ext), "external rows", len(ITEMS), "methods including separate seeds"
    )
    print(
        score[score.model == "macro"]
        .set_index("method")
        .loc[show, ["tpr", "auc", "tpr5", "fpr", "fpr_wrong", "external"]]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
