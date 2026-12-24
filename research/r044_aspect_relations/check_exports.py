"""Read the saved exports and compare their data to a fresh load of the verified CSVs."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from report import WORKBOOK, TITLE, content
from settings import DEST, MODELS, TAGS, require
from workbook_data import observations


def verify_html():
    text = (DEST / TITLE).read_text("utf-8")
    tag = '<script id="data" type="application/json">'
    require(text.count(tag) == 1 and "<!--DATA-->" not in text, "missing report payload")
    data = json.loads(text.split(tag, 1)[1].split("</script>", 1)[0])
    expected = json.loads(json.dumps(content(), allow_nan=False))
    require(data == expected, "offline data differ from CSV tables")
    return {k: len(v["data"]) for k, v in data["tables"].items()}


def match(observed, expected, key):
    if expected is None or isinstance(expected, str):
        require(expected == observed, (key, expected, observed))
    else:
        require(
            observed is not None
            and isclose(float(observed), expected, abs_tol=1e-11, rel_tol=1e-12),
            (key, expected, observed),
        )


def read_sheet(archive, number, expected_rows):
    node = ET.fromstring(archive.read(f"xl/worksheets/sheet{number}.xml"))
    pane = node.find(".//{*}pane")
    require(
        pane is not None and pane.get("state") == "frozen" and pane.get("ySplit") == "6", number
    )
    rows = node.findall(".//{*}sheetData/{*}row")
    require(int(rows[-1].get("r")) == expected_rows + 6, (number, "length"))
    body = {}
    formulas = 0
    for cell in node.findall(".//{*}sheetData/{*}row/{*}c"):
        ref = cell.get("r")
        v, f = cell.findtext("{*}v"), cell.findtext("{*}f")
        require(cell.get("t") != "e", (number, ref, v))
        if f is not None:
            require(v is not None and "#REF!" not in f, (number, ref, f))
            formulas += 1
        body[ref] = v
    return body, formulas


def scaled(row, field):
    value = row[field.rstrip("%")]
    return value / 100 if field.endswith("%") and value is not None else value


def verify_book(path):
    src = observations()
    fields = {
        "四模型对比": "total",
        "分模型检出": "grid",
        "逐条件计数": "detail",
        "分车型误报": "vehicles",
        "方位与邻域": "diagnostics",
        "随机对照": "controls",
        "投票贡献": "attribution",
        "右移配对": "shift",
        "正常图变换": "benign",
        "稳定性": "intervals",
        "方法说明": "names",
        "误报目标": "targets",
        "五中心比值": "ratio",
        "峰值位置": "position",
        "比值稳定性": "pairedCI",
        "补充误报": "relativeNormal",
    }
    # Percentages in Excel are fractions. Signed changes are already percentage points.
    checks = {
        "detail": (
            "E",
            "pos tp tpr% auc tpr5% fpr5% n fp fpr% wrong wrong_fp fpr_wrong% "
            "tp_method_only tp_five_only tpr_all% auc_all",
        ),
        "vehicles": ("F", "n fp fpr% correct fp_correct fpr_correct%"),
        "diagnostics": (
            "E",
            "n pearson spearman early_within15% middle_within15% late_within15% "
            "late_axis15% shared_angle_gap center_peak% peak_share",
        ),
        "controls": ("E", "observed% seed_101% seed_202% seed_303% control_mean% delta"),
        "attribution": ("E", "n late_only output_only both vote_only miss hits"),
        "shift": (
            "E",
            "original clean_wrong attack_correct n before after gained lost "
            "before_rate% after_rate% delta",
        ),
        "benign": (
            "E",
            "n before after both gained lost before_rate% after_rate% delta correct "
            "accuracy correct_fp fpr_correct%",
        ),
        "intervals": (
            "E",
            "point% reference% delta_ci low_ci high_ci mean% delta_repeat "
            "low_repeat high_repeat",
        ),
        "targets": (
            "D",
            "target% all% four% eight% l2% regular% wrong% external% "
            "normal_n normal_fp external_n external_fp",
        ),
        "ratio": (
            "E",
            "tpr% auc tpr5% fpr% wrong% external% pos tp n before after "
            "before_rate% after_rate% delta gained lost",
        ),
        "position": (
            "D",
            "n old_center_mean new_center_mean new_reverse_mean new_peak_mean "
            "old_center_best% new_reverse_best% initial_center_n followed_n fraction",
        ),
        "pairedCI": (
            "E",
            "point% reference% delta low high mean% repeat_delta minimum maximum wins repeats",
        ),
        "relativeNormal": (
            "E",
            "n before after both gained lost before_rate% after_rate% delta "
            "correct correct_fp fpr_correct%",
        ),
    }
    totals = {q["method"]: q for q in src["total"]}
    means = {(q["method"], q["model"]): q["all"] for q in src["grid"]}
    labels, models = src["names"], src["models"]
    labels = {**labels, src["supplement"]["method"]: src["supplement"]["display"]}
    other_models = src["supplement"]["models"]
    scopes = {**src["supplement"]["metrics"], **src["attacks"]}
    nr = formulas = 0
    with ZipFile(path) as archive:
        require(archive.testzip() is None, path)
        xml = ET.fromstring(archive.read("xl/workbook.xml"))
        titles = [n.get("name") for n in xml.findall(".//{*}sheet")]
        require(titles == list(fields), titles)
        for i, (name, field) in enumerate(fields.items(), 1):
            seq = src[field]
            cells, n = read_sheet(archive, i, len(seq))
            formulas += n

            def expect(row, start, expected):
                nonlocal nr
                for offset, value in enumerate(expected):
                    address = chr(ord(start) + offset) + str(row)
                    match(cells.get(address), value, (name, address))
                    nr += 1

            if field == "names":
                for row, key in enumerate(seq, 7):
                    expect(row, "B", [labels[key]])
                    expect(row, "G", [key])
                continue
            if field == "total":
                for row, key in enumerate(src["names"], 7):
                    q = totals[key]
                    grid = [g for g in src["grid"] if g["method"] == key]
                    expect(
                        row,
                        "B",
                        [
                            labels[key],
                            *[means[key, m] / 100 for m in MODELS],
                            q["tpr"] / 100,
                            mean(g["six"] for g in grid) / 100,
                            mean(g["l2"] for g in grid) / 100,
                            *[
                                scaled(q, k)
                                for k in ("auc", "tpr5%", "fpr%", "fpr_wrong%", "external%")
                            ],
                        ],
                    )
                continue
            for row, q in enumerate(seq, 7):
                if field == "grid":
                    values = [scaled(q, k + "%") for k in [*TAGS, "six", "l2", "all"]]
                    expect(
                        row,
                        "B",
                        [
                            labels[q["method"]],
                            models[q["model"]],
                            *values,
                            q["auc"],
                            q["tpr5"] / 100,
                            q["fpr"] / 100,
                            *[
                                scaled(q, k) if q[k[:-1]] is not None else "—"
                                for k in ("fpr_wrong%", "external%")
                            ],
                        ],
                    )
                    continue
                if field == "benign":
                    q["accuracy"] = q["correct"] / q["n"]
                if field == "position":
                    q["fraction"] = (
                        q["followed_n"] / q["initial_center_n"] if q["initial_center_n"] else "n.a."
                    )
                    label = "常规正常图" if q["role"] == "normal" else scopes[q["role"]]
                    expect(row, "B", [other_models[q["model"]], label])
                if field == "pairedCI":
                    expect(
                        row,
                        "B",
                        [labels[q["baseline"]], other_models[q["model"]], scopes[q["metric"]]],
                    )
                if field == "ratio":
                    expect(row, "D", [scopes[q["scope"]]])
                if field in (
                    "detail",
                    "shift",
                    "targets",
                    "ratio",
                    "relativeNormal",
                    "intervals",
                    "vehicles",
                    "attribution",
                    "benign",
                ):
                    active = (
                        other_models
                        if field in ("ratio", "relativeNormal")
                        else {"macro": "四模型平均", **models}
                    )
                    expect(row, "B", [labels[q["method"]], active[q["model"]]])
                if field in ("detail", "shift"):
                    expect(row, "D", [src["attacks"][q["attack"]]])
                start, keys = checks[field]
                expect(row, start, [scaled(q, k) for k in keys.split()])
    return {
        "sheets": len(fields),
        "formulas": formulas,
        "checked_cells": nr,
        "rows": {key: len(src[source]) for key, source in fields.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=DEST / WORKBOOK)
    args = parser.parse_args()
    require(args.workbook.is_absolute(), "absolute workbook path required")
    print(verify_book(args.workbook))
    print(verify_html())
