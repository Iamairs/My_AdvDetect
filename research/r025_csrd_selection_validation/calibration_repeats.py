"""Measure how normal-only calibration changes the fixed two-branch result."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnose import MODELS, ROOT, read_json, write_csv
from ensemble import partition_calibration, rescale
from equal_budget import prior_run

DEFAULT = 'configs/experiments/studies/aspect_reference/csrd_ensemble_calibration_repeats.yaml'


def metric(score, cal, alpha, eligible):
    rank = int(np.ceil((len(cal) + 1) * (1 - alpha))) - 1
    cut = np.partition(cal, rank)[rank]
    accepted = score > cut
    hit = (accepted[1:] & eligible).sum(axis=1) / eligible.sum(axis=1)
    return float(accepted[0].mean()), float(hit.mean())


def simulate(path, model, groups, baseline, branches, settings, alpha):
    with np.load(path, allow_pickle=False) as data:
        y, prediction = data['labels'], data['prediction']
        roles = {role: data[role] for role in dict.fromkeys([baseline, *branches])}
        success = (prediction[0, -len(y):] == y) & (prediction[1:, -len(y):] != y)
    assert all(score.shape[1] - len(y) == len(groups) for score in roles.values())
    raw = np.stack([roles[name] for name in branches], axis=0)
    records = []
    for code in range(settings['first_seed'], settings['first_seed'] + settings['repeats']):
        norm, threshold = partition_calibration(groups, code)
        idx = np.flatnonzero(threshold)
        adjusted = rescale(raw, norm).max(axis=0)
        base_fpr, base_tpr = metric(roles[baseline][:, len(groups):], roles[baseline][0, idx], alpha, success)
        for rule, arr in (*roles.items(), ('fixed_two_branch_max', adjusted)):
            fpr, tpr = metric(arr[:, len(groups):], arr[0, idx], alpha, success)
            records.append(dict(model=model, rule=rule, seed=code, n_scale=int(norm.sum()), n_threshold=len(idx),
                                fpr=fpr, tpr=tpr, fpr_delta=fpr-base_fpr, tpr_delta=tpr-base_tpr))
    return records


def summary(records):
    def bound(items, key):
        low, med, high = np.quantile([x[key] for x in items], [.05, .50, .95])
        return f'{med:.2%} [{low:.2%}, {high:.2%}]'

    text = ['# 固定方案对正常校准抽样的敏感性', '',
            '先锁定分支，正常校准场景反复在尺度拟合和报警线估计之间互斥拆分。'
            'CIFAR-10 用图像索引分组。各模型共享原评价图，区间是 50 次校准拆分的分位范围。', '',
            '| 分类器 | 规则 | 实际误报中位数及 5%–95% 分位范围 | 实际检出中位数及 5%–95% 分位范围 | 不提高误报且检出更好的拆分比例 |',
            '|---|---|---:|---:|---:|']
    for model, method in dict.fromkeys((r['model'], r['rule']) for r in records):
        rows = [r for r in records if (r['model'], r['rule']) == (model, method)]
        net = np.mean([r['fpr_delta'] <= 1e-12 and r['tpr_delta'] > 1e-12 for r in rows])
        text.append(f"| {MODELS.get(model, 'CIFAR-10 / ResNet18')} | {method} | {bound(rows, 'fpr')} | "
                    f"{bound(rows, 'tpr')} | {net:.0%} |")
    text.extend(['', 'MSTAR 的差值以旧四阶段内的自动方案为基准，CIFAR-10 以固定旧三阶段为基准。', '',
                 '- [各次拆分结果](splits.csv)', '- [输入指纹](manifest.json)', ''])
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    cfg = prior_run.config(ROOT / parser.parse_args().config)
    source, cifar, origin = [ROOT / cfg[key] for key in ('mstar_geometry_run', 'cifar_geometry_run', 'discovery_run')]
    branches = cfg['ensemble']['alternatives']['anchored_two']
    cal = np.asarray(read_json(origin / 'split.json')['calibration'])
    rows, signatures = [], {}
    for model in (*MODELS, 'cifar10_resnet18'):
        if model in MODELS:
            with np.load(origin / f'{model}_evaluation.npz', allow_pickle=False) as old:
                groups = old['scenes'][cal]
            path, base = source / f'{model}_evaluation.npz', 'baseline_coarse'
        else:
            groups = np.arange(read_json(cifar / 'audit.json')['normal_split_sizes']['calibration'])
            path, base = cifar / 'evaluation.npz', 'baseline_fixed'
        rows.extend(simulate(path, model, groups, base, branches, cfg['calibration_repetitions'], cfg['target_fpr']))
        signatures[model] = dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 groups=hashlib.sha256(groups.tobytes()).hexdigest())
    digest = hashlib.sha256(json.dumps([signatures, cfg, hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],
                                       sort_keys=True).encode('utf-8')).hexdigest()
    out = ROOT / cfg['output_root'] / f'calibration_repeats_{digest[:10]}'
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'splits.csv', rows)
    (out / 'manifest.json').write_text(json.dumps(dict(settings=cfg, signatures=signatures, rows=len(rows)), indent=2)+'\n', encoding='utf-8')
    (out / 'report.md').write_text(summary(rows), encoding='utf-8')
    print(f'RUN_DIR={out}\n{len(rows)} fixed-threshold rows', flush=True)


if __name__ == '__main__':
    main()
