"""统一SAR检测实验入口。所有相对路径按项目根目录解析。"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import torch
from advdetect.utils.artifacts import choose_device, create_run, finish_run, seed_everything
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.experiment import (prepare, fit_methods, score_and_calibrate, standard_evaluation,
    adaptive_evaluation, natural_evaluation, cost_evaluation, ablation_evaluation)


def main():
    # Windows redirected streams otherwise inherit the locale encoding.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiments/studies/sar_benchmark/mstar_resnet18.yaml')
    parser.add_argument('--run-dir')
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--stage', choices=['audit', 'fit', 'standard', 'adaptive', 'natural', 'cost', 'ablation', 'report', 'all'], default='all')
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    directory = resolve_path(args.run_dir) if args.run_dir else create_run(cfg, 'mstar-unified')
    if args.run_dir:
        saved = load_config(directory / 'config.yaml')
        if saved != cfg:
            raise ValueError('Resume must use the exact saved configuration; do not mutate an existing run')
    print('RUN_DIRECTORY=' + str(directory), flush=True)
    seed_everything(int(cfg['seed']))
    torch.set_num_threads(int(cfg['cpu_threads']))
    device = choose_device(cfg['device'])
    started = time.perf_counter()
    try:
        data, sources, manifest, model, metadata = prepare(cfg, directory, device)
        if args.stage == 'audit':
            finish_run(directory, 'audit_complete')
            return
        methods, ablations, selection = fit_methods(cfg, directory, data, model, metadata, device)
        model = methods['FS'].model  # identical shared classifier on fresh/resumed runs
        if args.stage == 'fit':
            finish_run(directory, 'fit_complete')
            return
        normal, thresholds = score_and_calibrate(cfg, directory, methods, data, device)
        if args.stage in ('standard', 'all'):
            standard_evaluation(cfg, directory, methods, data, device, model, metadata, normal, thresholds)
        if args.stage in ('adaptive', 'all'):
            adaptive_evaluation(cfg, directory, methods, data, device, normal, thresholds)
        if args.stage in ('natural', 'all'):
            natural_evaluation(cfg, directory, methods, data, sources, device, thresholds)
        if args.stage in ('cost', 'all'):
            cost_evaluation(cfg, directory, methods, data, device, model)
        if args.stage in ('ablation', 'all'):
            from research.r015_sar_benchmark.recovery import ablation_with_recovery
            ablation_with_recovery(cfg, directory, ablations, data, device)
        if args.stage in ('report', 'all'):
            from research.r015_sar_benchmark.reporting import report
            report(cfg, directory, methods, data, device)
        finish_run(directory, 'complete' if args.stage == 'all' else args.stage + '_complete', elapsed_seconds=time.perf_counter() - started)
    except BaseException as error:
        finish_run(directory, 'failed', error=repr(error), elapsed_seconds=time.perf_counter() - started)
        raise


if __name__ == '__main__':
    main()
