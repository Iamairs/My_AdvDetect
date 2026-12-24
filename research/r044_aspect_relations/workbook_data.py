"""Prepare typed scientific observations for the offline spreadsheet export."""

import argparse
from pathlib import Path
import json
import pandas as pd

from settings import DEST, MODELS, TAGS, require
from catalog import ATTACK_NAMES, ITEMS, MODEL_NAMES, FIVE
from addendum import panels


def rows(k):
    return pd.read_csv(DEST / (k + ".csv"), encoding="utf-8-sig", float_precision="round_trip")


def clean(x):
    return x.replace(" · ", " ")


def observations(preview=False):
    index = [k for k in ITEMS if ITEMS[k]["important"]] + [
        k for k in ITEMS if not ITEMS[k]["important"]
    ]
    methods = {k: clean(ITEMS[k]["display"]) for k in index}
    require(len(set(methods.values())) == len(index), "unique display keys")
    shots = rows("matrix_tpr")
    status = rows("model")
    long = rows("metrics")
    intervals = rows("bootstrap")
    samples = rows("repeat_summary")
    selected = ["model", "method", "metric", "baseline"]
    intervals = intervals.merge(
        samples, how="inner", on=selected, validate="one_to_one", suffixes=("_ci", "_repeat")
    )
    intervals = intervals[
        (intervals.baseline == FIVE)
        & (intervals.metric.isin(["all", "six", "l2", "normal", "external"]))
    ]
    ctl = rows("controls")
    grid = shots[shots.model != "macro"].merge(
        status[["model", "method", "auc", "tpr5"]], on=["model", "method"], validate="one_to_one"
    )
    payload = dict(
        names=methods,
        models={k: MODEL_NAMES[k] for k in MODELS},
        methodInfo={
            k: [ITEMS[k]["category"], ITEMS[k]["views"], ITEMS[k]["note"], ITEMS[k]["primary"]]
            for k in index
        },
        attacks=ATTACK_NAMES,
        total=rows("overall"),
        detail=long,
        grid=grid,
        vehicles=rows("vehicles"),
        controls=ctl[(ctl.scope == "all") & (ctl.metric.isin(["tpr", "external"]))],
        intervals=intervals,
        shift=rows("shift_paired") if not preview else pd.DataFrame(),
        benign=rows("normal_checks") if not preview else pd.DataFrame(),
        diagnostics=rows("diagnostics"),
        attribution=rows("attribution"),
    )
    if not preview:
        payload.update(
            supplement=panels(),
            targets=rows("operating_summary"),
            ratio=rows("relative_summary"),
            position=rows("relative_location"),
            pairedCI=rows("relative_stability"),
            relativeNormal=rows("relative_normal"),
        )
    for name, value in list(payload.items()):
        if not isinstance(value, pd.DataFrame):
            continue
        if name == "targets":
            value = value.assign(
                rank_model=value.model.map({k: i for i, k in enumerate(["macro", *MODELS])}),
                rank_method=value.method.map({k: i for i, k in enumerate(index)}),
            ).sort_values(["rank_model", "rank_method", "target"], kind="stable")
        elif name == "ratio":
            value = value.assign(
                rank_model=value.model.map(
                    {k: i for i, k in enumerate(payload["supplement"]["models"])}
                ),
                rank_scope=value.scope.map(
                    {k: i for i, k in enumerate(["all", "four", "eight", "six", "l2", *TAGS])}
                ),
            ).sort_values(["rank_model", "rank_scope"], kind="stable")
        elif "method" in value.columns and name not in ("pairedCI", "relativeNormal"):
            value = value.assign(order=value.method.map({k: i for i, k in enumerate(index)}))
            if "attack" in value.columns:
                value = value.assign(
                    order_attack=value.attack.map({k: i for i, k in enumerate(TAGS)})
                )
            value = value.sort_values(
                ["order"] + [a for a in ["model", "order_attack"] if a in value.columns],
                kind="stable",
            )
        payload[name] = json.loads(
            value.to_json(orient="records", force_ascii=False, double_precision=15)
        )
    return payload


def export(path, preview=False):
    payload = observations(preview)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf-8"
    )
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    require(args.data.is_absolute(), "use absolute staging directory")
    export(args.data, args.preview)
