"""Verify results saved by feature_shift.py and render the summary."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from feature_shift import LAYERS, METRICS
from layer_evidence import CASES, MODELS, ROOT, read


NAMES = dict(zip(MODELS, ('ResNet18', 'MobileNetV1', 'ViT-Tiny/16'), strict=True))
CONDITIONS = dict(zip(CASES, ('PGD 4/255', 'PGD 8/255', 'AutoAttack 4/255', 'AutoAttack 8/255'), strict=True))


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row, names):
    return tuple(row[name] for name in names)


def verify(out, prior, endpoints, joint):
    ids = read(prior / 'split.json')['evaluation']
    verified_endpoints, verified_joint = 0, 0
    for model in MODELS:
        with np.load(prior / f'{model}_evidence.npz', allow_pickle=False) as base:
            for case in CASES:
                with np.load(out / f'{model}_{case}.npz', allow_pickle=False) as saved:
                    pred, label = saved['predictions'][ids], saved['labels'][ids]
                    layers = list(saved['layers'])
                    metrics = list(saved['metrics'])
                    assert tuple(layers) == LAYERS and tuple(metrics) == METRICS
                    clean_correct = pred[:, 0] == label
                    attacked_wrong = pred[:, 1] != label
                    masks = {'all': np.ones(len(label), bool), 'clean_correct': clean_correct,
                             'successful': clean_correct & attacked_wrong,
                             'still_correct': clean_correct & ~attacked_wrong}
                    arrays = {'full': saved['full'][ids], 'pooled': saved['pooled'][ids]}
                    for row in endpoints:
                        if (row['model'], row['condition']) != (model, case):
                            continue
                        layer_names = layers if row['representation'] == 'full' else layers[1:5]
                        values = arrays[row['representation']][masks[row['cohort']],
                            0 if row['input_type'] == 'cached' else 1, :, metrics.index(row['metric'])].astype(float)
                        before = values[:, layer_names.index(row['start'])]
                        after = values[:, layer_names.index(row['end'])]
                        eligible = before > 1e-12
                        assert int(row['n']) == len(before) and int(row['ratio_n']) == np.count_nonzero(eligible)
                        assert np.isclose(float(row['pct_greater']), np.count_nonzero(after > before)/len(after))
                        if eligible.any():
                            assert np.isclose(float(row['median_ratio']), np.median(after[eligible]/before[eligible]))
                        verified_endpoints += 1
                    mask = masks['successful']
                    prior_key = f'pca_l2_log_ratio95__{case}'
                    targets = base[f'{prior_key}__ranks']
                    assert np.array_equal(np.array(ids)[mask], base[f'{prior_key}__ids'])
                    relative = arrays['full'][mask, 0, :, metrics.index('relative_l2')]
                    assert int(joint[model, case]['both']) == np.count_nonzero(
                        (relative[:, 4] > relative[:, 1]) & (targets[:, 3] > targets[:, 0]))
                    verified_joint += 1
    assert verified_endpoints == len(endpoints) and verified_joint == len(joint)
    (out / 'independent_check.json').write_text(json.dumps({
        'status': 'passed', 'endpoint_rows_verified': verified_endpoints,
        'joint_rows_verified': verified_joint,
    }, indent=2) + '\n', encoding='utf-8')


def plot(out, stages):
    keys = ('model', 'condition', 'input_type', 'layer')
    rows = {key(r, keys): r for r in stages
            if (r['cohort'], r['representation'], r['metric']) == ('successful', 'full', 'relative_l2')}
    fig, axes = plt.subplots(3, 2, figsize=(10.3, 8), sharex=True, sharey='row')
    layers = ('stage1', 'stage2', 'stage3', 'stage4')
    for i, model in enumerate(MODELS):
        for j, case in enumerate(CASES[:2]):
            ax = axes[i, j]
            for treatment, label, color in (('cached', 'Cached adversarial pair', '#1a686a'),
                                             ('sign_random', 'Matched random-sign control', '#bc6235')):
                points = [rows[model, case, treatment, layer] for layer in layers]
                def series(field):
                    return [100 * float(p[field]) for p in points]
                ax.plot(range(1, 5), series('median'), 'o-', color=color, label=label, linewidth=2)
                ax.fill_between(range(1, 5), series('p25'), series('p75'), color=color, alpha=.15, linewidth=0)
            ax.set_title(f'{NAMES[model]}  |  {CONDITIONS[case]}', loc='left', fontsize=10.5)
            ax.set_xticks(range(1, 5))
            ax.spines[['right', 'top']].set_visible(False)
            ax.grid(axis='y', color='#e3e8e8')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52, .951), ncols=2, frameon=False)
    fig.suptitle('MSTAR v3  |  How much does the same image change across stages?', fontsize=15)
    fig.supylabel('Relative feature shift (%)', fontsize=11)
    fig.supxlabel('Backbone stage   ·   Median and middle 50% of paired images', fontsize=10)
    fig.tight_layout(rect=(.035, .025, .99, .905), h_pad=2)
    fig.savefig(out / 'feature_shift_by_stage.png', dpi=190, facecolor='white')
    plt.close(fig)


def report(out, endpoints, joint, audit):
    keys = ('model', 'condition', 'start', 'end', 'metric', 'input_type', 'cohort', 'representation')
    lookup = {key(r, keys): r for r in endpoints}
    lines = [
        '# MSTAR v3 同图扰动前后的逐层特征变化', '',
        '使用三套固定分类器与上一轮匹配的 12 组缓存。2,425 张原图均重新推理，以下表格使用其中 1,940 张独立评价图。'
        '主表每组筛出原图判对、缓存图判错的原图，对同一批原图同时计算对抗扰动和随机对照。'
        '随机对照保留各像素变化的绝对值，允许方向翻转时独立随机翻转，受 [0,1] 边界限制时保留原方向。'
        '它检验的是这一类匹配随机方向对照。', '',
        '## 第 4 阶段相对于第 1 阶段', '',
        '每层先计算同一张图扰动前后完整特征的 L2 距离，再除以扰动前后特征各自 L2 长度之和。'
        '下表的“倍数”先对每张图算第 4 阶段与第 1 阶段变化的比，再取中位数。“逐段上升”要求 1→2→3→4 三次都上升。'
        '最后一列使用上次的 PCA 标准化距离，统计自身变化增大且离错误类正常参考也更远的同一批图。', '',
        '| 模型 | 条件 | 图数 | 对抗后段更大 | 对抗逐段上升 | 对抗中位倍数 | 随机后段更大 | 随机中位倍数 | 两种现象都发生 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for model in MODELS:
        for case in CASES:
            def row(start, end, metric, kind, cohort='successful', representation='full'):
                return lookup[model, case, start, end, metric, kind, cohort, representation]
            a, b = [row('stage1', 'stage4', 'relative_l2', kind) for kind in ('cached', 'sign_random')]
            lines.append(
                f"| {NAMES[model]} | {CONDITIONS[case]} | {a['n']} | {float(a['pct_greater']):.1%} | "
                f"{float(a['strict_rise']):.1%} | {float(a['median_ratio']):.2f} | {float(b['pct_greater']):.1%} | "
                f"{float(b['median_ratio']):.2f} | {joint[model, case]['both']} |"
            )
    lines.extend(['', '![逐层变化](feature_shift_by_stage.png)', '',
                  '## 改变距离口径与端点', '',
                  '下表仍使用原图正确、缓存图错判的同一批样本。表列为每张图末端/起点的中位数，括号内为大于 1 的比例。'
                  '进入分类器的特征向量（Head）、类别原始打分（Logits）与类别概率均保存；完整版还包括每元素均方根距离和四层池化向量。', '',
                  '| 模型 | 条件 | 原始 L2（阶段 4/1） | 每元素 RMS（阶段 4/1） | 归一化 L2（Head/Stem） | 原始 L2（Logits/Stem） | 原始 L2（概率/Stem） |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for model in MODELS:
        for case in CASES:
            cells = []
            for start, end, metric in (
                ('stage1','stage4','l2'), ('stage1','stage4','rms'), ('stem','head','relative_l2'),
                ('stem','logits','l2'), ('stem','probabilities','l2'),
            ):
                row = lookup[model, case, start, end, metric, 'cached', 'successful', 'full']
                cells.append(f"{float(row['median_ratio']):.3g} ({float(row['pct_greater']):.1%})")
            lines.append(f"| {NAMES[model]} | {CONDITIONS[case]} | " + " | ".join(cells) + " |")
    lines.extend(['', '不同端点、完整特征图与池化向量的维数和数值尺度不同。原始 L2、每元素 RMS 与相对 L2 回答不同口径的问题。'
                  '本实验沿用 MSTAR 分类器与缓存，是对论文现象在项目中的检验。', '',
                  '## 核验和数据', '',
                  f"正常图与缓存图预测相对上轮的重放差异均为 0。随机对照在像素幅度上的最大舍入误差为 "
                  f"{max(r['control_max_magnitude_error'] for r in audit):.3g}。下列 CSV 中比例为 0–1。", '',
                  '- [逐层分布](stage_summary.csv)',
                  '- [端点比较，含场景重采样区间、全部图和仍判对的图](endpoint_summary.csv)',
                  '- [与错误类别距离的联合统计](joint_with_wrong_class.csv)',
                  '- [输入和预测核验](verification.json)',
                  '- [独立复算](independent_check.json)', ''])
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    out = args.run.resolve()
    import yaml
    cfg = yaml.safe_load((out / 'config.yaml').read_text(encoding='utf-8'))
    endpoints = csv_rows(out / 'endpoint_summary.csv')
    joint = {key(r, ('model', 'condition')): r for r in csv_rows(out / 'joint_with_wrong_class.csv')}
    assert len(joint) == len(CASES)*len(MODELS)
    verify(out, ROOT / cfg['prior_run'], endpoints, joint)
    plot(out, csv_rows(out / 'stage_summary.csv'))
    report(out, endpoints, joint, read(out / 'verification.json'))
    print(f'Independently verified {len(endpoints)} endpoint rows and {len(joint)} joint rows')


if __name__ == '__main__':
    main()
