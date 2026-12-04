"""Quantify whether frozen clean-only choices supply complementary evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from diagnose import MODELS, ROOT, read_csv, read_json, write_csv
from equal_budget import prior_run
from report_budget import paired_macro, recount

DEFAULT = 'configs/experiments/studies/aspect_reference/csrd_selection_ensemble.yaml'


def partition_calibration(groups, seed):
    unique, index = np.unique(groups, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    norm_groups = order[:len(unique)//2]
    norm = np.isin(index, norm_groups)
    if not np.any(norm) or np.all(norm):
        raise ValueError('The calibration split has no disjoint normalization subset')
    return norm, ~norm


def scale_parameters(x, reference):
    negatives = np.log(np.maximum(x[:, 0, np.flatnonzero(reference)], 1e-12))
    median, high = np.quantile(negatives, [.50, .95], axis=1)
    return median, np.maximum(high - median, 1e-9)


def rescale(x, reference):
    median, spread = scale_parameters(x, reference)
    return (np.log(np.maximum(x, 1e-12)) - median[:, None, None]) / spread[:, None, None]


def actual_cost(keys):
    if len(set(keys)) > 1:
        feature = {}
        for key in keys:
            path = key.split('/')[1]
            for name, count in re.findall(r'(B\d+):(\d+)', path):
                feature[name] = max(feature.get(name, 0), int(count))
        if not feature:
            raise ValueError('The ensemble cost requires explicit component dimensions')
        return len(set(keys)), sum(feature.values()), len(feature)
    width, layers = keys[0].split('/')
    return 1, int(width), len(layers.split('+'))


def simulate(model, source, file, calibration_scenes, alternatives, opts, cfg, baseline, cases):
    index = {(r['model'] if 'model' in r else model, r['method']): r['key'] for r in read_csv(source / 'evaluation.csv')}
    with np.load(file, allow_pickle=False) as arrays:
        y, prediction = arrays['labels'], arrays['prediction']
        scenes = arrays['scenes'] if 'scenes' in arrays else arrays['ids']
        ncal = len(calibration_scenes)
        norm, cal = partition_calibration(calibration_scenes, opts['seed'])
        scored = np.r_[np.flatnonzero(cal), ncal + np.arange(len(y))]
        baselines = dict.fromkeys([baseline, *(x for members in alternatives.values() for x in members)])
        objects = {name: (arrays[name][:, scored], [index[model, name]]) for name in baselines}
        original = objects[baseline][0]
        _, masks, decisions, _ = recount(original, prediction[:, -len(y):], y, cfg['target_fpr'])

        add = []
        for name, members in alternatives.items():
            unique = {index[model, item]: item for item in members}
            component = np.stack([arrays[member] for member in unique.values()])
            adjusted = rescale(component, norm)
            for rule in opts['recipes']:
                merged = adjusted.mean(axis=0) if rule == 'mean' else adjusted.max(axis=0)
                objects[f'{name}_{rule}'] = merged[:, scored], list(unique)

        comparisons = []
        for name, (value, keys) in objects.items():
            records, _, assigned, _ = recount(value, prediction[:, -len(y):], y, cfg['target_fpr'])
            for row, case in zip(records, cases, strict=True):
                add.append(dict(model=model, method=name, case=case, **row))
            diff = (assigned[1:].astype(float) - decisions[1:]) * masks
            lo, hi = paired_macro(diff, masks, scenes, opts['seed'])
            qps, dimensions, nblocks = actual_cost(keys)
            comparisons.append(dict(model=model, method=name, baseline=baseline, qps=qps, dimensions=dimensions,
                                    num_blocks=nblocks, delta=float((diff.sum(axis=1) / masks.sum(axis=1)).mean()),
                                    low=float(lo), high=float(hi), normal_scale_count=int(norm.sum()), normal_cut_count=int(cal.sum())))
    return add, comparisons


def report(metrics, pairs):
    lines = ['# 分开校准的多配置评分融合', '',
             '各分支的层组合已由正常图选定。先用正常校准场景的一半，用对数分数中位数和 95% 分位数统一尺度。'
             '再用其余正常校准图设阈值。单规则对照也只使用后一半设阈值。', '',
             '多个拟合分支可共享特征提取。表中列出拟合优化次数和去重后的总主成分数。'
             '本轮是两个已知数据集上的探索性复评。', '',
             '| 分类器 | 方法 | 求解次数 / 总维数 | 同误报检出 | 独立阈值检出 / 正常误报率 | 基线差及 95% 区间（百分点） |',
             '|---|---|---:|---:|---:|---:|']
    for row in pairs:
        ids = [r for r in metrics if (r['model'], r['method']) == (row['model'], row['method'])]
        mean = lambda field: np.mean([r[field] / r['n_success'] for r in ids])
        false = ids[0]['frozen_fp'] / ids[0]['n_normal']
        name = MODELS.get(row['model'], 'CIFAR-10 / ResNet18')
        lines.append(f"| {name} | {row['method']} | {row['qps']} / {row['dimensions']} | {mean('matched_hits'):.2%} | "
                     f"{mean('frozen_hits'):.2%} / {false:.2%} | {100*row['delta']:+.2f} "
                     f"[{100*row['low']:+.2f}, {100*row['high']:+.2f}] |")
    lines.extend(['', 'MSTAR 对照为旧四点的自动选择。CIFAR-10 对照为旧三阶段固定组合。', '',
                  '- [逐条件指标](metrics.csv)', '- [场景配对区间和计算量](paired.csv)', '- [数据指纹](manifest.json)', ''])
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=DEFAULT)
    cfg = prior_run.config(ROOT / p.parse_args().config)
    opts = cfg['ensemble']
    source, cifar, origin = (ROOT / cfg[key] for key in ('mstar_geometry_run', 'cifar_geometry_run', 'discovery_run'))
    stats, pairs, provenance = [], [], {}
    split = read_json(origin / 'split.json')
    cal = np.asarray(split['calibration'])
    for model in (*MODELS, 'cifar10_resnet18'):
        if model in MODELS:
            with np.load(origin / f'{model}_evaluation.npz', allow_pickle=False) as archive:
                scenes = archive['scenes'][cal]
            parent, file, base = source, source / f'{model}_evaluation.npz', 'baseline_coarse'
        else:
            ncal = read_json(cifar / 'audit.json')['normal_split_sizes']['calibration']
            scenes = np.arange(ncal)
            parent, file, base = cifar, cifar / 'evaluation.npz', 'baseline_fixed'
        checked = read_json(parent / 'independent_check.json')['checked']
        if checked <= 0:
            raise ValueError('A source evaluation has not been independently recounted')
        cases = tuple(dict.fromkeys(row['condition'] for row in read_csv(parent / 'evaluation.csv')))
        result, comparison = simulate(model, parent, file, scenes, opts['alternatives'], opts, cfg, base, cases)
        stats.extend(result)
        pairs.extend(comparison)
        provenance[model] = dict(path=str(file.relative_to(ROOT)), sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps([provenance, cfg, script], sort_keys=True).encode('utf-8')).hexdigest()
    out = ROOT / cfg['output_root'] / f'ensemble_{digest[:10]}'
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'metrics.csv', stats)
    write_csv(out / 'paired.csv', pairs)
    (out / 'manifest.json').write_text(json.dumps(dict(inputs=provenance, config=cfg, metrics=len(stats),
                                                       pairings=len(pairs)), indent=2) + '\n', encoding='utf-8')
    (out / 'report.md').write_text(report(stats, pairs), encoding='utf-8')
    print(f'RUN_DIR={out}\n{len(stats)} metrics and {len(pairs)} paired summaries', flush=True)


if __name__ == '__main__':
    main()
