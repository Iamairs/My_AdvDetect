"""Verify full-width CSRD scores and compare to the corresponding truncated layouts."""
from __future__ import annotations

import argparse
import csv

import numpy as np
from sklearn.metrics import roc_curve

from full_width import CONDITIONS, METHODS, load_config, read_json, resolve_path, save_json
from metric_ablation import calibrate_threshold, write_csv
from metric_ablation_report import MODELS, auc
from report_budget import paired_macro


LABELS = {'full_channel_z': '不做 PCA，逐通道标准化', 'full_layer_rms': '不做 PCA，逐层统一尺度',
          'full_pca_z': '保留全部有效 PCA 分量'}


def measure(value, offsets, normal_correct, success, *, alpha=.05):
    calibration, clean, *adv = np.split(value, offsets)
    normal = clean[normal_correct]
    cut = calibrate_threshold(calibration, alpha)['threshold']
    matched_cut = np.sort(normal)[len(normal) - 1 - int(alpha * len(normal))]
    hits, stats = [], []
    for condition, sample, mask in zip(CONDITIONS, adv, success, strict=True):
        positive = sample[mask]
        target = np.r_[np.zeros(len(normal)), np.ones(len(positive))]
        fpr, tpr, _ = roc_curve(target, np.r_[normal, positive], drop_intermediate=False)
        detection = (sample > matched_cut) & mask
        expected = detection.sum() / mask.sum()
        np.testing.assert_allclose(tpr[fpr <= alpha].max(), expected)
        stats.append(dict(attack=condition, auroc=auc(clean, sample), auroc_success=auc(clean, positive),
                          tpr1=float(tpr[fpr <= .01].max()), tpr5=float(expected),
                          tpr10=float(tpr[fpr <= .10].max()), fixed_fpr=float((clean > cut).mean()),
                          fixed_tpr=float((positive > cut).mean()), normal_count=len(clean), success_count=int(mask.sum())))
        hits.append(detection)
    return stats, np.stack(hits)


def rows_for(run, prior, model, seed):
    variants = read_json(run / f'{model}_variants.json')['variants']
    assert len(variants) == len({v['key'] for v in variants}) == 12
    with (np.load(run / f'{model}_scores.npz', allow_pickle=False) as data,
          np.load(prior / f'{model}_scores.npz', allow_pickle=False) as old):
        for key in ('predictions', 'labels', 'scenes', 'split_offsets'):
            np.testing.assert_array_equal(data[key], old[key])
        offsets = data['split_offsets']
        np.testing.assert_array_equal(offsets, [200, *[200 + n * 2425 for n in range(1, 5)]])
        y, pred = data['labels'], data['predictions']
        correct = pred[0] == y
        success = correct & (pred[1:] != y)
        rows, summary = [], []
        for v in variants:
            key = v['key']
            count = v['layers']
            metric = v['metric']
            width = 96 if count == 3 else 384
            reference = f'diverse_{count}_{width}_{metric}'
            values = data[key]
            assert values.shape == (12325,) and np.isfinite(values).all()
            stats, hits = measure(values, offsets, correct, success)
            baseline, previous_hits = measure(old[reference], offsets, correct, success)
            gap = hits.astype(float) - previous_hits
            interval = paired_macro(gap, success, data['scenes'], seed)
            for row, base in zip(stats, baseline, strict=True):
                rows.append(dict(model=model, key=key, method=v['method'], layers=count, metric=metric,
                                 dimensions=v['width'], **row, baseline_auroc=base['auroc'], baseline_tpr5=base['tpr5'],
                                 baseline_fixed_fpr=base['fixed_fpr']))
            metric_fields = ('auroc', 'auroc_success', 'tpr1', 'tpr5', 'tpr10', 'fixed_fpr', 'fixed_tpr')
            summary.append(dict(model=model, key=key, method=v['method'], layers=count, metric=metric,
                                dimensions=v['width'], baseline_dimensions=width,
                                **{k: float(np.mean([r[k] for r in stats])) for k in metric_fields},
                                **{f'baseline_{k}': float(np.mean([r[k] for r in baseline])) for k in metric_fields},
                                tpr_low=float(interval[0]), tpr_high=float(interval[1])))
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    previous = resolve_path(config['previous_sweep'])
    meta = read_json(run / 'metadata.json')
    if meta['status'] != 'complete' or set(meta['models']) != set(MODELS):
        raise ValueError('Expected five completed backbones')
    rows, results = [], []
    for model in MODELS:
        measured, macro = rows_for(run, previous, model, config['paired_bootstrap_seed'])
        rows.extend(measured)
        results.extend(macro)
    write_csv(run / 'metrics.csv', rows)
    write_csv(run / 'summary.csv', results)
    save_json(run / 'verification.json', dict(models=list(MODELS), settings=len(results), conditions=len(rows),
                                              matched_thresholds='ROC cross-check'))
    text = ['# CSRD 保留全维特征的五骨干对照', '',
            '全维是指池化后保留全部通道。沿用原层、原权重、每类参考图和四组官方测试缓存。三层对照为 96 维，六层对照为 384 维。各层残差均按坐标数归一，使宽度不同的层贡献相同。所有特征变换仅在训练图上估计，报警线按 200 张正常验证图独立冻结。', '',
            '全通道版本分别比较逐通道标准化和逐层统一尺度。全 PCA 版本保留训练样本中所有数值非零的分量，并做原版同样的尺度标准化。L1 重评分使用对应 L2 已求出的共同权重。', '']
    with (previous / 'summary.csv').open('r', encoding='utf-8', newline='') as stream:
        old = {(r['model'], r['key']): r for r in csv.DictReader(stream)}
    text += ['## 截断基准的绝对值', '', '| 截断配置 | ' + ' | '.join(MODELS.values()) + ' |',
             '|---|' + '---:|' * len(MODELS)]
    for key, label in [('diverse_3_96_l2', '三层96维 L2'), ('diverse_3_192_l2', '三层192维 L2'),
                       ('diverse_3_384_l2', '三层384维 L2'), ('diverse_6_384_l2', '六层384维 L2'),
                       ('diverse_6_384_l1_rescore', '六层384维 L1')]:
        cells = [f"{float(old[model, key]['auroc']):.4f} / {float(old[model, key]['tpr5']):.2%}" for model in MODELS]
        text.append('| ' + ' | '.join([label, *cells]) + ' |')
    text += ['', '每格为全输出 AUROC / 5% 误报点检出率。', '']
    for layers in (3, 6):
        for metric in ('l2', 'l1_rescore'):
            text += [f'## {layers} 层 / {metric}', '', '| 方法 | ' + ' | '.join(MODELS.values()) + ' |',
                     '|---|' + '---:|' * len(MODELS)]
            for method in METHODS:
                entries = [r for r in results if (r['method'], r['layers'], r['metric']) == (method, layers, metric)]
                cells = [f"{r['dimensions']}维，{r['auroc'] - r['baseline_auroc']:+.4f} / {100 * (r['tpr5'] - r['baseline_tpr5']):+.2f}" for r in entries]
                text.append('| ' + ' | '.join([LABELS[method], *cells]) + ' |')
            text.append('')
    text += ['表格给出实际维数、相对原方案的 AUROC 变化和 5% 误报点检出变化（百分点）。样本级区间按父场景配对，条件于确定的 ROC 工作点。', '',
             '[逐条件指标](metrics.csv) · [平均值及配对区间](summary.csv) · [复核记录](verification.json)', '']
    (run / 'report.md').write_text('\n'.join(text), encoding='utf-8')
    print(f'Verified {len(rows)} condition rows and {len(results)} settings', flush=True)


if __name__ == '__main__':
    main()
