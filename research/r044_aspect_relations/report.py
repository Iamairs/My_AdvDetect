"""Build the offline report directly from the validated CSV tables."""

import argparse
import json
import pandas as pd
from settings import HERE, MODELS, DEST, OPT, TAGS, require
from catalog import ITEMS, ATTACK_NAMES, GROUPS, MODEL_NAMES
from reports_io import GROUPS as SCOPES
from addendum import panels

TITLE = "检测结果对比.html"
WORKBOOK = "检测结果明细.xlsx"


def table(name, cols=None, where=None):
    q = pd.read_csv(DEST / (name + ".csv"), encoding="utf-8-sig")
    if where is not None:
        q = q.loc[where(q)]
    if cols:
        q = q[cols.split()]
    return json.loads(
        q.to_json(orient="split", index=False, force_ascii=False, double_precision=12)
    )


def content(preview=False):
    data = dict(
        methods=ITEMS,
        attacks=ATTACK_NAMES,
        groups=GROUPS,
        models=MODEL_NAMES,
        scopes=SCOPES,
        seeds=OPT["relations"]["permute_seeds"],
        preview=preview,
        book=WORKBOOK if (DEST / WORKBOOK).exists() and not preview else None,
    )
    datasets = dict(
        cells=table(
            "metrics",
            "model method attack n pos tp fp wrong wrong_fp tp_five_only tp_method_only fp_five_only fp_method_only tpr auc tpr5 fpr5 fpr fpr_wrong tpr_all auc_all source",
        ),
        extra=table("external", "model method n fp fpr"),
        serial=table("vehicle_serial", "model method vehicle serial n fp fpr correct fp_correct"),
        averages=table("vehicle_averages"),
        types=table("vehicles"),
        split=table("repeat_summary"),
        ci=table("bootstrap"),
        control=table("controls", where=lambda q: q.scope == "all"),
        diag=table("diagnostics"),
        attribution=table("attribution"),
        paired=table("paired_features"),
        pose=table("pose_condition"),
        stable=table("stable_class"),
        threshold=table("calibration"),
    )
    if not preview:
        data["supplement"] = panels()
        datasets.update(
            shift=table("shift_summary"),
            peaks=table("shift_peaks"),
            benign=table("normal_checks"),
            targets=table("operating_summary"),
            targetCells=table("operating_cells", "model method target attack pos tp tpr n fp fpr"),
            targetCuts=table("operating_calibration"),
            ratios=table("relative_summary"),
            ratioN=table("relative_normal"),
            ratioExt=table("relative_vehicles"),
            ratioPos=table("relative_location"),
            ratioCuts=table("relative_calibration"),
            ratioCI=table("relative_stability"),
            ratioShift=table("relative_shift"),
            ratioChange=table("relative_changes"),
        )
    data["tables"] = datasets
    require(len(datasets["cells"]["data"]) == len(ITEMS) * len(MODELS) * len(TAGS), "grid length")
    return data


def write(preview=False):
    payload = content(preview)
    text = (HERE / "report.html").read_text("utf-8")
    for tag, part in [("CSS", "report.css"), ("SCRIPT", "report.js")]:
        marker = "<!--" + tag + "-->"
        require(text.count(marker) == 1, marker)
        text = text.replace(marker, (HERE / part).read_text("utf-8"))
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    target = DEST / ("主表预览.html" if preview else TITLE)
    target.write_text(text.replace("<!--DATA-->", data), "utf-8")
    print(target.name, target.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    write(p.parse_args().preview)
