"""Replay frozen MSTAR scores and benchmark exact early decisions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import chain
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml

from diagnose import ROOT, read_csv, read_json, write_csv
from ensemble import partition_calibration, scale_parameters
from equal_budget import prior_run
from geometry import pack
from screening import Bank, evaluate

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_ensemble_screening.yaml'


def measure(name, builder, queries, labels, decisions, thresholds, repetitions):
    rows = []
    with threadpool_limits(limits=2):
        inputs = (*builder, *queries, labels, thresholds)
        full, _ = evaluate(*inputs, screen=False)
        np.testing.assert_array_equal(full, decisions)
        for reverse in (False, True):
            indices = slice(None, None, -1) if reverse else slice(None)
            ordered = (*builder[indices], *queries[indices], labels, thresholds[indices])
            fast, counts = evaluate(*ordered)
            np.testing.assert_array_equal(full, fast)
            durations = [[], []]
            for _ in range(repetitions):
                for i, active in enumerate((False, True)):
                    found, timings = evaluate(*ordered, screen=active)
                    np.testing.assert_array_equal(full, found)
                    durations[i].append(timings['elapsed_seconds'])
            rows.append(dict(model=name, first='uniform_anchor' if reverse else 'global_balanced', n=len(labels),
                             second_solves=counts['second_solved'], early_reject=counts['certain_reject'],
                             upper_bound_accept=counts['certain_accept'], baseline_ms=1000*float(np.median(durations[0])),
                             screened_ms=1000*float(np.median(durations[1])), repetitions=repetitions))
    return rows


def write_report(output, rows):
    table = ['# 固定双分支报警的等价求解对照', '',
             '第一分支超过阈值时直接报警。否则，用第一分支已经找到的可行权重估计第二分支的代价。'
             '只要这个上界低于第二分支阈值，第二次拟合就可以省掉。边界和其余样本继续完整求解。', '',
             '运行耗时为固定特征上的 CPU 求解时间，包含路由判断。每个顺序先完成一次热身，再记录三次中位数。', '',
             '| 模型 | 第一分支 | 第二分支实际求解数 | 所有样本数 | 完整求解耗时（ms） | 提前判定耗时（ms） |',
             '|---|---|---:|---:|---:|---:|']
    for row in rows:
        table.append(f"| {row['model']} | {row['first']} | {row['second_solves']} | {row['n']} | "
                     f"{float(row['baseline_ms']):.1f} | {float(row['screened_ms']):.1f} |")
    (output / 'report.md').write_text('\n'.join(table + ['']), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--report-only')
    parser.add_argument('--normal-only', action='store_true')
    args = parser.parse_args()
    if args.report_only:
        output = ROOT / args.report_only
        write_report(output, read_csv(output / 'timings.csv'))
        return
    analysis = prior_run.config(ROOT / args.config)
    source = ROOT / analysis['mstar_geometry_run']
    original = ROOT / analysis['discovery_run']
    cfg = yaml.safe_load((original / 'config.yaml').read_text(encoding='utf-8'))
    snapshot = ROOT / cfg['source_snapshot']
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import fit_transform, transform

    snapshot_cfg = yaml.safe_load((ROOT / cfg['configuration_run'] / 'config.yaml').read_text(encoding='utf-8'))
    bound = read_json(ROOT / snapshot_cfg['prior_run'] / 'verification.json')
    branch_order = analysis['ensemble']['alternatives']['anchored_two']
    cases = () if args.normal_only else prior_run.CASES
    signed = read_json(original / 'discovered.json')
    lock = read_json(source / 'locked_before_cache.json')
    if sha256_file(source / 'locked_before_cache.json') != read_json(source / 'audit.json')['lock_sha256']:
        raise ValueError('Frozen geometry choices changed')
    split = read_json(original / 'split.json')
    cal, eva = [np.asarray(split[key]) for key in ('calibration', 'evaluation')]
    base, cache = ROOT / cfg['dataset'], ROOT / cfg['cache']
    if sha256_file(base / 'conversion_manifest.json') != read_json(cache / 'inputs.json')['conversion_manifest_sha256']:
        raise ValueError('Cache and dataset manifest differ')
    input_datasets = [MstarImages(base / part) for part in ('train', 'test')]
    settings = {**analysis, 'normal_only': args.normal_only, 'output_root': str(ROOT / analysis['output_root'])}
    label = 'csrd-ensemble-screening-clean' if args.normal_only else 'csrd-ensemble-screening'
    output = create_run(settings, label)
    print(f'RUN_DIR={output}', flush=True)
    all_rows = []
    try:
        device = torch.device(cfg['device'])
        torch.set_num_threads(2)
        for name in prior_run.MODELS:
            path = ROOT / cfg['weights'] / cfg['checkpoints'][name]
            if sha256_file(path) != signed[name]['checkpoint_sha256']:
                raise ValueError(f'Classifier differs for {name}')
            state = torch.load(path, map_location='cpu', weights_only=True)
            validate_classifier_dataset(state, base)
            model = MstarClassifier(state).to(device).eval()
            points = prior_run.discover(model, torch.stack([input_datasets[0][i][0] for i in range(2)]).to(device), 10)
            options = lock['models'][name]['rules']
            spec = [options[branch] for branch in branch_order]
            selected = sorted(set(chain.from_iterable(option[0] for option in spec)))
            actual = {p.path: p for p in points}
            hooks = [actual[signed[name]['retained'][i]['path']] for i in selected]
            for idx, hook in zip(selected, hooks, strict=True):
                expected = signed[name]['retained'][idx]
                assert asdict(hook) == {key: expected[key] for key in asdict(hook)}
            n = cfg['batch_size']
            _, train = prior_run.capture(model, hooks, prior_run.clean_batches(input_datasets[0], n), device)
            with threadpool_limits(limits=2):
                params = [fit_transform(x, 96) for x in train]
                bank = {i: transform(x, p).numpy() for i, x, p in zip(selected, train, params, strict=True)}
            with np.load(original / f'{name}_normal_scores.npz', allow_pickle=False) as archive:
                refs = archive['refs']
            libraries = [pack({i: values[refs] for i, values in bank.items()}, blocks, dims) for blocks, dims in spec]
            prepared = [Bank.fit(v, cfg['eta'], cfg['gap_limit'], prior_run.CertifiedSimplexQP) for v in libraries]

            def extract(batches):
                logits, raw = prior_run.capture(model, hooks, batches, device)
                features = {i: transform(x, p).numpy() for i, x, p in zip(selected, raw, params, strict=True)}
                return logits.argmax(axis=1), [pack(features, blocks, dims) for blocks, dims in spec]

            current, q = extract(prior_run.clean_batches(torch.utils.data.Subset(input_datasets[1], eva.tolist()), n))
            predictions, views = [current], [q]
            for case in cases:
                file = cache / name / case / 'adv_images.npy'
                if sha256_file(file) != bound['models'][name]['cached_cases'][case]['images_sha256']:
                    raise ValueError(f'Cached inputs differ for {name}/{case}')
                data = np.load(file, mmap_mode='r', allow_pickle=False)
                current, q = extract(torch.from_numpy(data[eva[i:i+n]]) for i in range(0, len(eva), n))
                predictions.append(current)
                views.append(q)
            with np.load(original / f'{name}_evaluation.npz', allow_pickle=False) as archive:
                groups = archive['scenes'][cal]
                np.testing.assert_array_equal(predictions, archive['prediction'][:len(cases)+1, eva])
            with np.load(source / f'{name}_evaluation.npz', allow_pickle=False) as archive:
                values = np.stack([archive[branch][:len(cases)+1] for branch in branch_order])
            norm, cut = partition_calibration(groups, analysis['ensemble']['seed'])
            median, spread = scale_parameters(values, norm)
            adjusted = ((np.log(np.maximum(values, 1e-12)) - median[:, None, None]) / spread[:, None, None]).max(axis=0)
            rank = int(np.ceil((cut.sum() + 1) * (1 - cfg['target_fpr']))) - 1
            threshold = np.sort(adjusted[0, np.flatnonzero(cut)])[rank]
            expected = adjusted[:, len(cal):].reshape(-1) > threshold
            cuts = np.exp(median + spread * threshold)
            queries = [np.concatenate(part) for part in zip(*views, strict=True)]
            labels = np.stack(predictions).reshape(-1)
            all_rows.extend(measure(name, prepared, queries, labels, expected, cuts,
                                    analysis['timing_repetitions']))
            print(f'{name}: verified {len(labels)} decisions in each ordering.', flush=True)
            del model
        write_csv(output / 'timings.csv', all_rows)
        save_json(output / 'audit.json', dict(frozen_source=str(source.relative_to(ROOT)),
                                              source_lock=sha256_file(source / 'locked_before_cache.json'),
                                              discrepancies=0, rows=len(all_rows)))
        write_report(output, all_rows)
    except Exception as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
