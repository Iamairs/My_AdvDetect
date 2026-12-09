"""Verify saved detections and append backbone comparisons to the shared report."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluate_six_attacks import folds, read_json, resolve_path, save_json, load_config


METHODS = ('CSRD', 'FS', 'LID', 'MD', 'LR', 'DoFA')
GROUPS = [('扰动预算 4/255', [f'{a}_4_255' for a in ('pgd', 'autoattack', 'fgsm', 'bim')]),
          ('扰动预算 8/255', [f'{a}_8_255' for a in ('pgd', 'autoattack', 'fgsm', 'bim')]),
          ('CW 与 DeepFool', ['cw', 'deepfool'])]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify(run):
    rows, details = read_csv(run / 'by_condition.csv'), read_csv(run / 'metrics.csv')
    config = load_config(run / 'config.yaml')
    assert len(rows) == 60 and len(details) == 180
    with np.load(run / 'scores.npz', allow_pickle=False) as data:
        y, scenes = data['labels'], data['scenes']
        partitions = list(folds(y, scenes, config['selection_rules']))
        for row in rows:
            method, condition = row['method'], row['condition']
            success = (data['clean_pred'] == y) & (data[f'{condition}_pred'] != y)
            np.testing.assert_array_equal(success, data[f'{condition}_success'])
            assert int(success.sum()) == int(row['n_positive'])
            counts = np.zeros(5)
            for fold, (_, cal, test, _) in enumerate(partitions):
                normal, changed = data[f'{method}_clean'][test], data[f'{method}_{condition}'][test]
                positive = changed[success[test]]
                def rank_auc(negative, positive):
                    n, m = len(negative), len(positive)
                    return (rankdata(np.r_[negative, positive])[n:].sum() - m * (m + 1) / 2) / (n * m)
                n = len(normal)
                matched = np.sort(normal)[n - int(.05 * n) - 1]
                calibration = np.sort(data[f'{method}_clean'][cal])
                threshold = calibration[int(np.ceil((len(cal) + 1) * .95)) - 1]
                values = [rank_auc(normal, positive), rank_auc(normal, changed),
                          int((positive > matched).sum()), int((positive > threshold).sum()),
                          int((normal > threshold).sum())]
                expected = next(r for r in details if r['condition'] == condition and
                                r['method'] == method and int(r['fold']) == fold)
                np.testing.assert_allclose(values, [float(expected[k]) for k in
                    ('auroc', 'auroc_all', 'n_hit', 'n_frozen_hit', 'n_frozen_fp')], rtol=0, atol=1e-12)
                counts += np.asarray(values) * [n, n, 1, 1, 1]
            counts /= [len(y), len(y), success.sum(), success.sum(), len(y)]
            np.testing.assert_allclose(counts, [float(row[k]) for k in
                ('auroc', 'auroc_all', 'tpr5', 'frozen_tpr', 'frozen_fpr')], rtol=0, atol=1e-12)
    save_json(run / 'verification.json', dict(status='passed', rows=60, folds=180))
    return rows


def section(title, rows, run):
    records = {(r['condition'], r['method']): r for r in rows}
    audit = read_json(run / 'audit.json')
    text = ['## ' + title, '', f"正常分类正确 {audit['clean_correct']:,}/2,425 张。攻击直接针对本组分类器生成。"
            f"CSRD 三层维数为 {audit['widths']}，总计 96 维。", '']
    for heading, conditions in GROUPS:
        text += ['### ' + heading, '', '| 检测方法 | ' + ' | '.join(
            f"**{c.split('_')[0]}**<br>成功 {int(records[c, 'CSRD']['n_positive']):,} 张" for c in conditions) + ' |',
            '| :--- | ' + ' | '.join([':---:'] * len(conditions)) + ' |']
        cells = {}
        for c in conditions:
            for metric, spec in [('auroc', '.4f'), ('tpr5', '.2%')]:
                values = {m: format(Decimal(records[c, m][metric]), spec) for m in METHODS}
                ranks = sorted(set(values.values()), key=lambda s: Decimal(s.rstrip('%')), reverse=True)
                for m, value in values.items():
                    rank = ranks.index(value)
                    cells[c, m, metric] = f"{('🟦', '🟧')[rank]} **{value}**" if rank < 2 else value
        for m in METHODS:
            text.append('| ' + ' | '.join([f'**{m}**' if m == 'CSRD' else m] +
                [cells[c, m, 'auroc'] + '<br>' + cells[c, m, 'tpr5'] for c in conditions]) + ' |')
        text.append('')
    text += ['同俯角独立场景校准的实际正常误报率依次为 ' + '、'.join(
        f"{m} {float(records['pgd_4_255', m]['frozen_fpr']):.2%}" for m in METHODS) + '。', '',
        '[逐条件原始结果](../../../' + (run / 'by_condition.csv').relative_to(resolve_path('.')).as_posix() + ')', '']
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite')
    suite = resolve_path(parser.parse_args().suite)
    completed = read_json(suite / 'completed.json')
    all_rows = {}
    for name in ('mobilenet_v3_large', 'vgg19'):
        all_rows[name] = verify(resolve_path(completed[name]['detectors']))
    historical = read_csv(resolve_path('outputs/mstar_baselines_six_attacks/20261208_214720_mstar-baselines-six-attacks_429e15/comparison_with_csrd.csv'))
    aconv = read_csv(resolve_path('outputs/mstar_aconvnet_direct_detectors/20261209_000125_mstar-aconvnet-direct-detectors_52e76f/by_condition.csv'))
    combined = historical + aconv + [row for rows in all_rows.values() for row in rows]
    assert len(combined) == 360
    identity = [(row['model'], row['condition'], row['method']) for row in combined]
    assert len(set(identity)) == len(identity)
    fields = ['model', 'condition', 'method', 'n_clean', 'n_positive', 'auroc', 'auroc_all',
              'tpr5', 'frozen_tpr', 'frozen_fpr', 'old_fpr']
    with (suite / 'all_backbones_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in combined)
    with (suite / 'all_backbones_wide.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['model', 'condition', 'n_positive'] + [f'{m}_{k}' for m in METHODS for k in
            ('auroc', 'auroc_all', 'tpr5', 'frozen_tpr', 'frozen_fpr', 'old_fpr')]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for model, condition in dict.fromkeys((r['model'], r['condition']) for r in combined):
            group = [r for r in combined if r['model'] == model and r['condition'] == condition]
            assert len(group) == 6 and len({int(r['n_positive']) for r in group}) == 1
            row = dict(model=model, condition=condition, n_positive=group[0]['n_positive'])
            row.update({f'{r["method"]}_{key}': r[key] for r in group for key in
                        ('auroc', 'auroc_all', 'tpr5', 'frozen_tpr', 'frozen_fpr', 'old_fpr')})
            writer.writerow(row)
    document = resolve_path('docs/studies/csrd_anchor_improvements/MSTAR检测结果分组对照.md')
    text = document.read_text(encoding='utf-8')
    marker = '\n<!-- backbone-extension -->\n'
    text = text.split(marker)[0].rstrip() + marker + '\n'
    for name, title in [('mobilenet_v3_large', 'MobileNetV3-Large'), ('vgg19', 'VGG19')]:
        text += section(title, all_rows[name], resolve_path(completed[name]['detectors'])) + '\n'
    v1 = read_csv(resolve_path('outputs/mstar_baselines_six_attacks/20261208_214720_mstar-baselines-six-attacks_429e15/comparison_with_csrd.csv'))
    v1 = [r for r in v1 if r['model'] == 'mobilenet_v1']
    text += '## MobileNetV1 与 MobileNetV3-Large 对比\n\n十个攻击条件等权平均，每格为 AUROC／5% 误报上限检出率。\n\n| 方法 | MobileNetV1 | MobileNetV3-Large | 检出率差值 |\n|---|---:|---:|---:|\n'
    for method in METHODS:
        a = [r for r in v1 if r['method'] == method]
        b = [r for r in all_rows['mobilenet_v3_large'] if r['method'] == method]
        av, bv = [np.mean([float(r[k]) for r in a]) for k in ('auroc', 'tpr5')], [np.mean([float(r[k]) for r in b]) for k in ('auroc', 'tpr5')]
        text += f'| {method} | {av[0]:.4f}／{av[1]:.2%} | {bv[0]:.4f}／{bv[1]:.2%} | {(bv[1]-av[1])*100:+.2f} 个百分点 |\n'
    text += '\nMobileNetV3-Large 随机初始化，采用与 V1 相同的增强与训练划分。新骨干的 CSRD 参考图由其正常训练特征重新确定，浅层通道数限制下三层预算为 24、32、40。VGG19 的三层预算为 32、32、32。两组层位只用正常训练图确定。表中指标属于现有数据上的比较，测试切片此前已参与项目探索。\n'
    text += '\nCSRD 在 V3 的平均 AUROC／低误报检出率为 0.9285／73.36%，在 VGG19 为 0.9036／62.33%。将 17° 验证集阈值直接迁移到 15° 测试图时，两者正常误报率分别为 58.06% 和 59.96%。各表报告的 ROC 5% 检出率与这一固定阈值迁移指标应同时说明。\n'
    relative = suite.relative_to(resolve_path('.')).as_posix()
    text += '\n六种骨干合计 360 组检测结果已合并，包含成功样本和全部攻击输出两种 AUROC、低误报检出率、固定阈值检出率及实际误报率。'
    text += f' [全部结果长表](../../../{relative}/all_backbones_metrics.csv) · [全部结果并排表](../../../{relative}/all_backbones_wide.csv)\n'
    if '[MobileNetV3-Large](#mobilenetv3-large)' not in text:
        text = text.replace('[A-ConvNet](#a-convnet)', '[A-ConvNet](#a-convnet) · [MobileNetV3-Large](#mobilenetv3-large) · [VGG19](#vgg19)', 1)
    document.write_text(text, encoding='utf-8', newline='\n')
    save_json(suite / 'report.json', dict(status='complete', document=str(document), new_rows=120))
    print(document, flush=True)


if __name__ == '__main__':
    main()
