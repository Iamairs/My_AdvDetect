"""Fit LID and DoFA on development data and merge the frozen rendering comparison."""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from filelock import FileLock

from advdetect.utils.artifacts import sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.mstar_render_comparison.evaluate import evaluate_all
from scripts.studies.mstar_render_comparison.report import render_report
from scripts.studies.mstar_render_comparison.run import read_json, write_csv, write_json


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def merge_tables(base, supplements, keys):
    rows = {tuple(row[key] for key in keys): row for row in base}
    if len(rows) != len(base):
        raise ValueError("Baseline table contains duplicate keys")
    for supplement in supplements:
        for row in supplement:
            key = tuple(row[name] for name in keys)
            if row["method"] not in {"LID", "DoFA"}:
                raise ValueError("Supplement attempted to replace another detector")
            rows[key] = row
    columns = list(dict.fromkeys(column for row in rows.values() for column in row))
    return [{column: row.get(column, "") for column in columns} for row in rows.values()]


def run(config):
    study = load_config(config["study_config"])
    output = resolve_path(study["output_root"])
    directory = output / "supervised_completion"
    directory.mkdir(exist_ok=True)
    archive_journal = read_json(resolve_path(config["archive_journal"]))
    if archive_journal["status"] != "complete":
        raise ValueError("Attack archives must be complete before supplemental evaluation")
    if not set(config["methods"]) <= {"LID", "DoFA"}:
        raise ValueError("Only LID and DoFA belong in this supplement")
    binding = {
        "config": config, "study": study,
        "archive_journal_sha256": sha256_file(resolve_path(config["archive_journal"])),
        "evaluate_script_sha256": sha256_file(Path(__file__).with_name("evaluate.py")),
    }
    state_file = directory / "progress.json"
    with FileLock(directory / "completion.lock", timeout=0):
        if state_file.is_file():
            state = read_json(state_file)
            if state["binding"] != binding:
                raise ValueError("Supervised completion configuration changed")
        else:
            state = {"binding": binding, "status": "running", "completed": {}, "baseline": {}}
            for filename in ("offline_detection.csv", "clean_detection.csv", "completed_detection.csv"):
                source = output / filename
                target = directory / f"baseline_{filename}"
                target.write_bytes(source.read_bytes())
                state["baseline"][filename] = sha256_file(target)
            write_json(state_file, state)
        for filename, digest in state["baseline"].items():
            if sha256_file(directory / f"baseline_{filename}") != digest:
                raise ValueError("Frozen baseline table changed")
        try:
            for method in config["methods"]:
                for model in config["models"]:
                    for variant in config["variants"]:
                        current = copy.deepcopy(study)
                        current["evaluation"].update(
                            methods=[method], batch_size=config["batch_size"], device=config["device"],
                        )
                        archives = [
                            path for token, path in archive_journal["archives"].items()
                            if token.startswith(f"{variant}/{model}/")
                        ]
                        current["evaluation"]["archives"] = {variant: {model: archives}}
                        prefix = f"supplement_{model}_{variant}_{method.lower()}_"
                        print(f"补跑 {model}/{variant}/{method}", flush=True)
                        evaluate_all(
                            current, {model: {variant: output / f"train_{model}_{variant}"}}, output,
                            resolve_path(study["sqrt_root"]), resolve_path(study["linear_root"]),
                            summary_prefix=prefix,
                        )
                        evaluation = [
                            row for row in read_csv(output / f"{prefix}offline_detection.csv")
                            if row["method"] == method
                        ]
                        if len(evaluation) != len(current["evaluation"]["conditions"]) or any(
                            row["status"] != "complete" for row in evaluation
                        ):
                            raise ValueError("Supplemental evaluation has missing conditions")
                        state["completed"][prefix] = method
                        evaluation_tables = [
                            [row for row in read_csv(output / f"{name}offline_detection.csv")
                             if row["method"] == detector]
                            for name, detector in state["completed"].items()
                        ]
                        clean_tables = [
                            [row for row in read_csv(output / f"{name}clean_detection.csv")
                             if row["method"] == detector]
                            for name, detector in state["completed"].items()
                        ]
                        combined = merge_tables(
                            read_csv(directory / "baseline_offline_detection.csv"), evaluation_tables,
                            ("backbone", "variant", "condition", "method"),
                        )
                        clean = merge_tables(
                            read_csv(directory / "baseline_clean_detection.csv"), clean_tables,
                            ("backbone", "variant", "class_name", "method"),
                        )
                        write_csv(output / "offline_detection.csv", combined)
                        write_csv(output / "completed_detection.csv", [row for row in combined if row["status"] == "complete"])
                        write_csv(output / "clean_detection.csv", clean)
                        write_json(state_file, state)
                        print(f"完成 {model}/{variant}/{method}，结果表 {render_report(output)}", flush=True)
        except BaseException:
            state["status"] = "failed"
            write_json(state_file, state)
            raise
        state["status"] = "complete"
        write_json(state_file, state)
        print("LID、DoFA 全部补齐", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/studies/mstar_linear_supervised_completion.yaml")
    args = parser.parse_args()
    run(load_config(args.config))
