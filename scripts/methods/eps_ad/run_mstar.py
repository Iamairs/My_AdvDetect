"""Run one explicit stage of the MSTAR EPS-AD adaptation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train-score", "cache-eps", "fit-kernel", "evaluate", "all"))
    parser.add_argument("--config", default="configs/experiments/methods/eps_ad/mstar_v3.yaml")
    parser.add_argument("--work-dir")
    parser.add_argument("--result-dir")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    import yaml

    from advdetect.utils.config import load_config, resolve_path

    config = load_config(args.config, args.overrides)
    work = resolve_path(args.work_dir or config["output_root"])
    result = resolve_path(args.result_dir) if args.result_dir else work / "evaluation"
    if args.stage in ("evaluate", "all"):
        if config["calibration"]["protocol"] not in ("source_val", "target_scene_holdout"):
            parser.error("evaluation requires --set calibration.protocol=source_val or target_scene_holdout")
        if result.exists():
            parser.error(f"evaluation directory already exists: {result}; provide a new --result-dir")

    from advdetect.utils.artifacts import choose_device, save_json, sha256_file
    from research.r019_eps_ad.experiment import cache_train_eps, evaluate, fit_kernels
    from research.r019_eps_ad.training import load_score, train_score

    device = choose_device(config["device"])
    work.mkdir(parents=True, exist_ok=True)
    (work / f"{args.stage}_config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    score_checkpoint = work / "score_best.pt"
    try:
        if args.stage in ("train-score", "all"):
            score_checkpoint = train_score(config, work, device)
        elif not score_checkpoint.is_file():
            raise FileNotFoundError(f"Score checkpoint is missing: {score_checkpoint}")
        if args.stage in ("cache-eps", "evaluate", "all"):
            score = load_score(config, score_checkpoint, device)
        if args.stage in ("cache-eps", "all"):
            cache_train_eps(config, score, score_checkpoint, work, device)
        if args.stage in ("fit-kernel", "all"):
            fit_kernels(config, score_checkpoint, work, device)
        if args.stage in ("evaluate", "all"):
            evaluate(config, score, score_checkpoint, work, result, device)
        save_json(work / "status.json", {"status": "complete", "stage": args.stage,
                                          "score_checkpoint": str(score_checkpoint),
                                          "score_sha256": sha256_file(score_checkpoint),
                                          "device": str(device)})
    except BaseException as error:
        save_json(work / "status.json", {"status": "failed", "stage": args.stage, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
