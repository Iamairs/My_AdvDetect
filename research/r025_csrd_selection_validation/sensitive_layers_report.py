"""Recount sensitive-layer CSRD predictions and report scene-paired effects."""
from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np

from metric_ablation_report import MODELS
from sensitive_layers import CONDITIONS, VARIANTS, load_config, measure, resolve_path, save_json, write_csv
from mstar_swin_vgg19 import read_json


LABELS = {'fixed': '原版固定三层', 'largest_change': '特征位移最大的三层',
          'benign_adjusted': '按正常变化校正后选三层', 'development_detector': '开发集检出率最高的三层',
          'stable_equal': '稳定层与两个敏感层，等权', 'stable_weighted': '同一层组合，提高稳定层权重',
          'inconsistency': '仅看两组参考拟合冲突', 'joint_and_inconsistency': '联合拟合误差与冲突融合'}
BENIGN = ('dark', 'bright', 'low_contrast', 'shift')


def intervals(deltas, success, scenes, repetitions, seed):
    _, groups = np.unique(scenes, return_inverse=True)
    cluster_count = int(groups.max()) + 1
    count = lambda series: np.stack([np.bincount(groups, weights=x, minlength=cluster_count) for x in series])
    numer, denom = count(deltas), count(success)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(0, repetitions, 50):
        draws = rng.integers(cluster_count, size=(min(50, repetitions - len(values)), cluster_count))
        votes = numer[:, draws].sum(axis=2) / denom[:, draws].sum(axis=2)
        values.extend(votes.mean(axis=0))
    return np.quantile(values, [.025, .975])


def audit_model(run, model, rows, config):
    choices = read_json(run / f'{model}_choices.json')['choices']
    verified = []
    with np.load(run / f'{model}_scores.npz', allow_pickle=False) as pack:
        scenes = pack['scenes']
        hit_sets = {method: np.empty((len(CONDITIONS), len(scenes)), dtype=bool) for method in VARIANTS}
        eligible = np.empty((len(CONDITIONS), len(scenes)), dtype=bool)
        deployment = {method: np.empty((len(CONDITIONS), len(scenes)), dtype=bool) for method in VARIANTS}
        cover = np.zeros((len(CONDITIONS), len(scenes)), dtype=int)
        for choice in choices:
            fold, family = choice['fold'], choice['development_family']
            test = choice['test_ids']
            dev = choice['dev_ids']
            assert len(test) + len(dev) == len(scenes) and not set(scenes[test]) & set(scenes[dev])
            for k, condition in enumerate(CONDITIONS):
                if condition.startswith(family):
                    continue
                prefix = f'{fold}_{family}_{k + 2}'
                success, correct = pack[f'{prefix}_success'], pack[f'{prefix}_correct']
                cover[k, test] += 1
                eligible[k, test] = success
                for method in VARIANTS:
                    key = f'{prefix}_{method}'
                    clean, adv, *rest = pack[key]
                    benign = dict(zip(BENIGN, rest[:-1], strict=True))
                    measured, hit = measure(clean, adv, benign, pack[f'{key}_cal'], correct, success)
                    np.testing.assert_array_equal(hit, rest[-1])
                    archived = rows[model, str(fold), family, condition, method]
                    for metric, value in measured.items():
                        np.testing.assert_allclose(float(archived[metric]), value, atol=1e-12)
                    verified.append((archived, measured))
                    hit_sets[method][k, test] = hit
                    deployment[method][k, test] = (adv > measured['tau']) & success
        assert np.all(cover == 1)
    output = []
    baseline = hit_sets['fixed']
    for method in VARIANTS:
        data = [d for r, d in verified if r['method'] == method]
        areas = []
        for condition in CONDITIONS:
            split = [d for r, d in verified if r['method'] == method and r['condition'] == condition]
            areas.append(np.average([v['auroc'] for v in split], weights=[v['n_clean'] for v in split]))
        hit = hit_sets[method]
        paired = hit.astype(float) - baseline
        lo, hi = intervals(paired, eligible, scenes, config['bootstrap_repeats'], config['paired_bootstrap_seed'])
        condition_tpr = (hit.sum(axis=1) / eligible.sum(axis=1)).tolist()
        combined = dict(model=model, method=method, auroc=float(np.mean(areas)), tpr5=float(np.mean(condition_tpr)),
                        fixed_tpr=float(np.mean(deployment[method].sum(axis=1) / eligible.sum(axis=1))),
                        delta=float(np.mean(paired.sum(axis=1) / eligible.sum(axis=1))), low=float(lo), high=float(hi),
                        gain=int((hit & ~baseline).sum()), loss=int((~hit & baseline).sum()))
        if method == 'joint_and_inconsistency':
            difference = hit.astype(float) - hit_sets['stable_weighted']
            low, high = intervals(difference, eligible, scenes, config['bootstrap_repeats'],
                                  config['paired_bootstrap_seed'])
            combined.update(gap_delta=float(np.mean(difference.sum(axis=1) / eligible.sum(axis=1))),
                            gap_low=float(low), gap_high=float(high))
        else:
            combined.update(gap_delta=None, gap_low=None, gap_high=None)
        for key in ('frozen_fpr', *[f'fpr_{name}' for name in BENIGN]):
            combined[key] = float(np.average([d[key] for d in data], weights=[d['n_clean'] for d in data]))
        combined.update({f'tpr5_{a}': v for a, v in zip(CONDITIONS, condition_tpr, strict=True)})
        output.append(combined)
    return output, len(verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    meta = read_json(run / 'metadata.json')
    if meta['status'] != 'complete' or set(meta['models']) != set(MODELS):
        raise ValueError('Expected a complete five-backbone run')
    config = load_config(run / 'config.yaml')
    with (run / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        rows = {(r['model'], r['fold'], r['development_family'], r['condition'], r['method']): r
                for r in csv.DictReader(stream)}
    summary, verified = [], 0
    for model in MODELS:
        result, count = audit_model(run, model, rows, config)
        summary.extend(result)
        verified += count
    assert verified == len(rows) == len(MODELS) * config['folds'] * len(CONDITIONS) * len(VARIANTS)
    write_csv(run / 'summary.csv', summary)
    save_json(run / 'verification.json', dict(metrics=verified, models=list(MODELS),
                                              scene_heldout=True, each_chip_per_condition=1))
    report = ['# 敏感层与稳定层约束的 CSRD 对照', '',
              '沿用五种 MSTAR 分类器、每类 64 张参考图和既有四组数字样本。正常训练集拟合 PCA。每个配置取三层、每层 32 维。按父场景三折，使用另两折的一个扰动来源选层，用本折的另一来源评价，两种方向均运行。AutoAttack 与 PGD 方法有技术相关性。已有图像及缓存曾用于项目开发，本轮按探索性复评解释。', '',
              '稳定层先要求同类中心判别能力处于允许范围，再以正常变化下的误报率和特征变化选定。分别比较等权和稳定层占 60% 的共同拟合。拟合冲突等于有共同权重要求的最小代价减去两组分别最小化的加权代价。联合分数在开发正常图上以中位数和 95% 分位数统一尺度，再取总误差与冲突的最大值。', '',
              '下表为分类正确的正常图误报率对齐至 5% 后，成功扰动样本的检出率。每格为绝对检出率及相对固定版的变化，变化单位为百分点。', '',
              '| 方法 | ' + ' | '.join(MODELS.values()) + ' | 平均变化 |',
              '|---|' + '---:|' * (len(MODELS) + 1)]
    for method in VARIANTS:
        model_rows = [r for r in summary if r['method'] == method]
        report.append('| ' + ' | '.join([LABELS[method], *(f"{r['tpr5']:.2%} / {100*r['delta']:+.2f}" for r in model_rows),
                                          f"{100*np.mean([r['delta'] for r in model_rows]):+.2f}"]) + ' |')
    report += ['', '## 层的位置与冲突项的独立贡献', '',
               '| 模型 | 选中最多的稳定层／次数 | 选中最多的敏感层／次数 | 仅加入冲突信号的检出变化及 95% 区间（百分点） |',
               '|---|---|---|---:|']
    for model, title in MODELS.items():
        archived = read_json(run / f'{model}_choices.json')['choices']
        selected = [record['layouts']['stable_equal'] for record in archived]
        anchors = Counter(layers[0] for layers in selected)
        responsive = Counter(layer for layers in selected for layer in layers[1:])
        row = next(r for r in summary if r['model'] == model and r['method'] == 'joint_and_inconsistency')
        anchor_counts = '、'.join(f'{layer} ×{count}' for layer, count in anchors.most_common(2))
        response_counts = '、'.join(f'{layer} ×{count}' for layer, count in responsive.most_common(2))
        report.append(f"| {title} | {anchor_counts} | {response_counts} | {100*row['gap_delta']:+.2f} "
                      f"[{100*row['gap_low']:+.2f}, {100*row['gap_high']:+.2f}] |")
    report += ['', '## 冻结阈值下的误报', '',
               '阈值用原验证集的独立 200 张正常图设定。下表对五个模型等权平均。亮暗、对比度和平移使用与开发阶段相同的变化类型，图像场景按折互斥。', '',
               '| 方法 | 正常图 | 变暗 | 变亮 | 降对比度 | 平移 | 冻结阈值检出 |',
               '|---|---:|---:|---:|---:|---:|---:|']
    for method in VARIANTS:
        model_rows = [r for r in summary if r['method'] == method]
        keys = ('frozen_fpr', *[f'fpr_{b}' for b in BENIGN], 'fixed_tpr')
        report.append('| ' + ' | '.join([LABELS[method], *(f'{np.mean([r[k] for r in model_rows]):.2%}' for k in keys)]) + ' |')
    report += ['', '逐折 AUROC、全部扰动及成功子集指标见明细。配对区间以父场景为单位重采样，条件于既定的选层和比较阈值。', '',
               '[逐折指标](metrics.csv) · [模型均值与配对区间](summary.csv) · [复核记录](verification.json)', '']
    (run / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    print(f'{verified} rows reproduced from saved scores', flush=True)


if __name__ == '__main__':
    main()
