"""Independently verify mechanism results and report scene-paired uncertainty."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluate_six_attacks import folds, load_config, read_json, resolve_path, save_json, write_rows


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    run = resolve_path(parser.parse_args().run)
    config = load_config(run / 'config.yaml')
    assert read_json(run / 'metadata.json')['status'] == 'evaluation_complete'
    rows = read_csv(run / 'metrics.csv')
    summary = read_csv(run / 'by_model.csv')
    normal = read_csv(run / 'normal_relations.csv')
    pair_rows, extra = [], []
    checked = 0
    for model in config['mechanism']['models']:
        with np.load(run / f'{model}_scores.npz', allow_pickle=False) as data:
            labels, scenes = data['labels'], data['scenes']
            partitions = list(folds(labels, scenes, config['selection_rules']))
            condition_names = list(dict.fromkeys(r['condition'] for r in rows if r['model'] == model))
            for row in (r for r in rows if r['model'] == model):
                method, condition, fold = row['method'], row['condition'], int(row['fold'])
                _, cal, test, _ = partitions[fold]
                success = (data['normal_pred'] == labels) & (data[f'{condition}_pred'] != labels)
                np.testing.assert_array_equal(success, data[f'{condition}_success'])
                neg, all_changed = data[f'{method}_normal'][test], data[f'{method}_{condition}'][test]
                pos = all_changed[success[test]]
                n, m = len(neg), len(pos)
                area = (rankdata(np.r_[neg, pos])[n:].sum() - m * (m + 1) / 2) / (n * m)
                area_all = (rankdata(np.r_[neg, all_changed])[n:].sum() - n * (n + 1) / 2) / (n * n)
                matched = np.sort(neg)[n - int(.05 * n) - 1]
                normal_cal = np.sort(data[f'{method}_normal'][cal])
                threshold = normal_cal[int(np.ceil((len(cal) + 1) * .95)) - 1]
                values = [area, area_all, (pos > matched).sum(), (pos > threshold).sum(), (neg > threshold).sum()]
                np.testing.assert_allclose(values, [float(row[k]) for k in
                    ('auroc', 'auroc_all', 'n_hit', 'n_frozen_hit', 'n_frozen_fp')], rtol=0, atol=1e-12)
                checked += 1
            _, group_ids = np.unique(scenes, return_inverse=True)
            count = group_ids.max() + 1
            draws = np.random.default_rng(config['mechanism']['seed']).integers(
                count, size=(config['mechanism']['bootstrap_repeats'], count))
            for comparator in ('independent', 'last96', 'linear_relation', 'shuffled_identity'):
                numerator, denominator, gained, lost = [], [], 0, 0
                for condition in condition_names:
                    shared, baseline = np.zeros(len(labels), bool), np.zeros(len(labels), bool)
                    for fold, (_, _, test, _) in enumerate(partitions):
                        shared[test] = data[f'shared_{condition}_fold{fold}_hit']
                        baseline[test] = data[f'{comparator}_{condition}_fold{fold}_hit']
                    success = data[f'{condition}_success']
                    gained += int((shared & ~baseline).sum())
                    lost += int((~shared & baseline).sum())
                    numerator.append(np.bincount(group_ids, weights=shared.astype(float) - baseline, minlength=count))
                    denominator.append(np.bincount(group_ids, weights=success, minlength=count))
                num, den = np.stack(numerator), np.stack(denominator)
                samples = (num[:, draws].sum(2) / den[:, draws].sum(2)).mean(0)
                lo, hi = np.quantile(samples, [.025, .975])
                pair_rows.append(dict(model=model, baseline=comparator, gained=gained, lost=lost,
                    mean_gain=float((num.sum(1) / den.sum(1)).mean()), low=float(lo), high=float(hi)))
            for condition in condition_names:
                success = data[f'{condition}_success']
                shared_hit = np.zeros(len(labels), bool)
                for fold, (_, _, test, _) in enumerate(partitions):
                    shared_hit[test] = data[f'shared_{condition}_fold{fold}_hit']
                for name, mask in [('clean_correct', data['normal_pred'] == labels), ('clean_wrong', data['normal_pred'] != labels),
                                   ('detected', success & shared_hit), ('missed', success & ~shared_hit)]:
                    role = 'normal' if name.startswith('clean') else condition
                    if not mask.any():
                        continue
                    joint, independent = data[f'shared_{role}'][mask], data[f'independent_{role}'][mask]
                    bound = data[f'lower_bound_{role}'][mask]
                    assert np.min(joint - bound - .001 / 64) > -2e-5
                    extra.append(dict(model=model, condition=condition, group=name, count=int(mask.sum()),
                        relation=float(data[f'linear_relation_{role}'][mask].mean()),
                        true_class_relation=float(data[f'true_relation_{role}'][mask].mean()),
                        shared=float(joint.mean()), independent=float(independent.mean()),
                        gap=float((joint - independent).mean()), bound_nonzero=float((bound > 0).mean()),
                        bound_ratio=float(np.mean(bound / joint.clip(1e-12)))))
    write_rows(run / 'gain_intervals.csv', pair_rows)
    write_rows(run / 'detected_missed.csv', extra)
    save_json(run / 'verification.json', dict(status='passed', fold_rows=checked,
        checks=['independent rank AUROC', 'scene thresholds', 'success labels', 'theoretical bound', 'scene bootstrap']))
    titles = {'resnet18': 'ResNet18', 'mobilenet_v1': 'MobileNetV1', 'vit_tiny_patch16': 'ViT-Tiny/16', 'swin_t': 'Swin-T', 'vgg19': 'VGG19'}
    lines = ['# CSRD 跨层机制检验结果', '',
        '实验清单在本轮诊断前确定，见 [机制检验清单](机制检验清单.md)。五个冻结骨干各评价 PGD、AutoAttack 的 4/255 和 8/255，共 20 个条件。沿用既有 96 维空间版、同身份参考及缓存预测。属于既有数据上的机制诊断。', '',
        '## 正常关系是否能泛化', '',
        '正常训练图按父场景留出 25% 选择岭回归系数。使用类别条件的带截距线性映射，从浅层 32 维预测中深层 64 维。R² 相对同类训练均值预测，比例为真实对应的均方误差除以三种类内打乱对应的平均误差。数值大于零的 R²、低于 1 的比例表示存在正常关系预测收益。', '',
        '| 骨干 | 17° 留出正常图 R² | 15° 正常图 R² | 15° 真实／打乱误差 |', '|---|---:|---:|---:|']
    for m in titles:
        a = next(r for r in normal if r['model'] == m and r['role'] == 'cal17')
        b = next(r for r in normal if r['model'] == m and r['role'] == 'normal')
        lines.append(f"| {titles[m]} | {float(a['r2_vs_class_mean']):.3f} | {float(b['r2_vs_class_mean']):.3f} | {float(b['real_shuffle_ratio']):.3f} |")
    lines += ['', '## 检测对照', '', '每格为四个条件等权平均的 AUROC／ROC 正常误报上限 5% 的检出率。分数均只依赖预测类别。', '',
              '| 骨干 | 共同拟合 | 逐层独立拟合 | 深层单层 96 维 | 线性关系残差 | 共同减独立 | 打乱参考身份 |', '|---|---:|---:|---:|---:|---:|---:|']
    for m in titles:
        cells = []
        for method in ('shared', 'independent', 'last96', 'linear_relation', 'constraint_gap', 'shuffled_identity'):
            r = next(r for r in summary if r['model'] == m and r['method'] == method)
            cells.append(f"{float(r['auroc']):.4f}／{float(r['tpr5']):.2%}")
        lines.append('| ' + ' | '.join([titles[m], *cells]) + ' |')
    lines += ['', '## 共同拟合到底多检出了多少', '', '括号内为按父场景重抽 1000 次得到的条件区间，单位为百分点。正值表示共同拟合检出更多。区间仅反映这批冻结样本与模型，不包括重新训练与重新选层的不确定性。', '',
              '| 骨干 | 对逐层独立 | 对深层 96 维 | 对线性残差 | 对身份打乱 |', '|---|---:|---:|---:|---:|']
    for m in titles:
        cells = []
        for comparator in ('independent', 'last96', 'linear_relation', 'shuffled_identity'):
            r = next(r for r in pair_rows if r['model'] == m and r['baseline'] == comparator)
            cells.append(f"{r['mean_gain']*100:+.2f}（{r['low']*100:+.2f}, {r['high']*100:+.2f}）")
        lines.append('| ' + ' | '.join([titles[m], *cells]) + ' |')
    lines += ['', '## 各单层与总分', '', '单层各使用自身的 32 维特征，参考图身份固定。这张表用于防止只选深层作为单层对照。', '',
              '| 骨干 | 浅层 32 维 | 中层 32 维 | 深层 32 维 | 共同拟合 96 维 |', '|---|---:|---:|---:|---:|']
    for m in titles:
        values = [next(r for r in summary if r['model'] == m and r['method'] == method) for method in
                  ('single_0', 'single_1', 'single_2', 'shared')]
        lines.append('| ' + ' | '.join([titles[m], *(f"{float(r['tpr5']):.2%}" for r in values)]) + ' |')
    lines += ['', '## 检出与漏检样本、理论下界', '',
              '关系残差为按预测类别计算的均方范数。各组对四个攻击条件的组均值等权汇总。下界占比分别对每个检出样本计算下界除以实际总分再平均。', '',
              '| 骨干 | 正常正确图残差 | 检出攻击残差 | 漏检攻击残差 | 检出样本下界非零比例 | 下界占总分 |', '|---|---:|---:|---:|---:|---:|']
    for m in titles:
        def avg(group, key):
            return np.mean([r[key] for r in extra if r['model'] == m and r['group'] == group])
        lines.append(f"| {titles[m]} | {avg('clean_correct', 'relation'):.3f} | {avg('detected', 'relation'):.3f} | "
                     f"{avg('missed', 'relation'):.3f} | {avg('detected', 'bound_nonzero'):.2%} | {avg('detected', 'bound_ratio'):.2%} |")
    lines += ['', '## 本轮能够支持与不能支持的说法', '',
              '1. 五个骨干的正常跨层关系均有留出预测收益。15° 的类内 R² 为 0.247–0.375，真实对应的误差约为打乱对应的 60%–72%。关系存在，但远未精确决定全部深层特征。', '',
              '2. 按预测类别计算的关系残差具有检测能力，而且检出攻击的残差平均更高。正常错判图也常出现较高残差，漏检攻击更接近正常图。这支持一种不一致性解释，同时表明分数并不专属于恶意扰动。', '',
              '3. 五个骨干共享相对独立的低误报检出增益为 1.60–3.58 个百分点，场景配对区间均高于零。独立拟合已经有较高检测能力，不能把总分的全部效果归因于共享约束。新增与丢失的逐样本计数单独归档。', '',
              '4. 多层不保证超过任何单层。Swin-T 的浅层 32 维检出率为 48.15%，高于共同拟合的 40.38%；VGG19 浅层为 69.88%，也高于共同拟合的 67.87%。共同拟合优于本轮的深层 96 维对照，仍不足以支持普遍的多层优势。', '',
              '5. MobileNetV1 的线性残差检出率为 91.22%，共同拟合为 91.15%，配对区间跨零；对应 AUROC 也是线性残差略高。这个骨干上没有证据说明必须使用共同 QP。', '',
              '6. VGG19 单用共同减独立的代价差值检出率为 74.09%，高于总分的 67.87%，其他四骨干代价差均较弱。当前总分的组合方式具有骨干依赖性。', '',
              '7. 理论下界在数值上成立，在许多检出攻击上非零，但平均只占总分约 1%–11%。因此可作为条件性解释，无法据此证明对抗样本必然被检出。', '',
              '本轮结论限定于五个冻结骨干及标准 PGD/AutoAttack 历史缓存。未重新训练分类器、未使用独立新数据、未覆盖本轮新增自适应攻击或 SAR 专项攻击。参数网格中的岭系数都选到 0.01 下边界，这一结果只评价已声明网格。参考身份打乱采用三个预设种子分数均值，包含平均化影响。']
    rel = '../../../' + run.relative_to(resolve_path('.')).as_posix()
    lines += ['', '逐条件指标、误报、检出与漏检组分数、理论界及新增／丢失样本均归档。身份打乱分数为三个预设种子的分数均值。单层 32 维与单层 96 维均保留。', '',
              f'[逐条件指标]({rel}/by_condition.csv) · [新增与丢失]({rel}/paired.csv) · [检出与漏检组诊断]({rel}/detected_missed.csv) · [复核]({rel}/verification.json)']
    document = resolve_path('docs/studies/csrd_anchor_improvements/机制检验结果.md')
    document.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print(document, flush=True)


if __name__ == '__main__':
    main()
