"""Recount the paired CSRD factorial and render pre-specified contrasts."""
from __future__ import annotations

import argparse
import math

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from metric_ablation import CONDITIONS, MEASURES, load_config, read_json, resolve_path, save_json, write_csv
from report_budget import paired_macro


MODELS = dict(resnet18='ResNet18', mobilenet_v1='MobileNetV1', vit_tiny_patch16='ViT-Tiny/16',
              swin_t='Swin-T', vgg19='VGG19')
BASE = 'diverse_3_96_l2'
CONTRASTS = {
    '96维：3→4层': (BASE, 'diverse_4_96_l2'),
    '96维：3→6层': (BASE, 'diverse_6_96_l2'),
    '每层32维：3→4层': (BASE, 'diverse_4_128_l2'),
    '每层32维：3→6层': (BASE, 'diverse_6_192_l2'),
    '3层：96→192维': (BASE, 'diverse_3_192_l2'),
    '3层：96→384维': (BASE, 'diverse_3_384_l2'),
    '3层96维：方差收缩L2': (BASE, 'diverse_3_96_shrink_l2'),
    '3层96维：单位化L2': (BASE, 'diverse_3_96_unit_l2'),
    '3层96维：余弦重评分': (BASE, 'diverse_3_96_cosine_rescore'),
    '3层96维：L1重评分': (BASE, 'diverse_3_96_l1_rescore'),
    '6层96维：相似→互补候选': ('nearby_6_96_l2', 'diverse_6_96_l2'),
    '6层192维：相似→互补候选': ('nearby_6_192_l2', 'diverse_6_192_l2'),
}
POST_HOC = {
    '6层384维标准L2': (BASE, 'diverse_6_384_l2'),
    '6层384维L1重评分': (BASE, 'diverse_6_384_l1_rescore'),
    '4层192维标准L2': (BASE, 'diverse_4_192_l2'),
    '384维：3→6层': ('diverse_3_384_l2', 'diverse_6_384_l2'),
}


def auc(normal, changed):
    return float(roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(changed))], np.r_[normal, changed]))


def recount(model, run, seed):
    variants = read_json(run / f'{model}_variants.json')
    descriptions = {r['key']: r for r in variants['variants']}
    unavailable = {(r['layout'], r['layers'], r['width']) for r in variants.get('unavailable', [])}
    assert len(descriptions) == len(variants['variants'])
    assert all(f'diverse_{count}_{width}_{measure}' in descriptions
               for count in (2, 3, 4, 6) for width in ({96, 192, 384, 32 * count})
               for measure in MEASURES if ('diverse', count, width) not in unavailable)
    with np.load(run / f'{model}_scores.npz', allow_pickle=False) as data:
        y = data['labels']
        predictions = data['predictions']
        clean_correct = predictions[0] == y
        success = (predictions[1:] != y) & clean_correct
        offsets = data['split_offsets']
        np.testing.assert_array_equal(offsets, [200, *[200 + 2425 * n for n in range(1, 5)]])
        assert len(y) == 2425 and predictions.shape == (5, 2425)
        rows, hits = [], {}
        for key, info in descriptions.items():
            cal, clean, *attacks = np.split(data[key], offsets)
            assert len(attacks) == 4 and all(len(batch) == len(y) for batch in [clean, *attacks])
            assert np.isfinite(data[key]).all()
            target = .05
            cut = np.sort(cal)[math.ceil((len(cal) + 1) * (1 - target)) - 1]
            good = np.sort(clean[clean_correct])
            matched = {k: good[len(good) - 1 - math.floor(k * len(good))] for k in (.01, target, .10)}
            hits[key] = np.stack([v > matched[target] for v in attacks]) & success
            for i, (condition, adv) in enumerate(zip(CONDITIONS, attacks, strict=True)):
                pos = adv[success[i]]
                roc_labels = np.r_[np.zeros(len(good)), np.ones(len(pos))]
                fpr, tpr, _ = roc_curve(roc_labels, np.r_[good, pos], drop_intermediate=False)
                matched_tpr = {int(100 * rate): float((pos > bound).mean()) for rate, bound in matched.items()}
                np.testing.assert_allclose(list(matched_tpr.values()), [tpr[fpr <= r].max() for r in matched])
                rows.append(dict(model=model, condition=condition, key=key, layout=info['layout'],
                                 layers=info['layers'], width=info['width'], dimension=info['dimension'], metric=info['metric'],
                                 n_normal=len(clean), n_success=len(pos), auroc=auc(clean, adv),
                                 auroc_success=auc(clean, pos), tpr1=matched_tpr[1], tpr5=matched_tpr[5], tpr10=matched_tpr[10],
                                 fixed_fpr=float((clean > cut).mean()), fixed_tpr=float((pos > cut).mean())))
        macro = {key: {field: float(np.mean([r[field] for r in rows if r['key'] == key]))
                       for field in ('auroc', 'auroc_success', 'tpr1', 'tpr5', 'tpr10', 'fixed_fpr', 'fixed_tpr')}
                 for key in descriptions}
        comparisons = []
        for label, (reference, changed) in {**CONTRASTS, **POST_HOC}.items():
            a, b = macro[reference], macro[changed]
            gap = hits[changed].astype(float) - hits[reference]
            interval = paired_macro(gap, success, data['scenes'], seed)
            comparisons.append(dict(model=model, contrast=label, reference=reference, changed=changed,
                                    scope='planned' if label in CONTRASTS else 'post_hoc',
                                    auc_delta=b['auroc'] - a['auroc'], tpr5_delta=b['tpr5'] - a['tpr5'],
                                    tpr5_low=float(interval[0]), tpr5_high=float(interval[1]),
                                    tpr1_delta=b['tpr1'] - a['tpr1'], tpr10_delta=b['tpr10'] - a['tpr10'],
                                    frozen_fpr_delta=b['fixed_fpr'] - a['fixed_fpr']))
    return rows, macro, comparisons, variants['replay_mismatches']


def render_figure(run, models, macros):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), layout='constrained', sharey=True)
    counts = (2, 3, 4, 6)
    dims = (96, 192, 384)
    panels = [(counts, lambda n: f'diverse_{n}_96_l2', '96 total dimensions', 'Number of layers'),
              (counts, lambda n: f'diverse_{n}_{32 * n}_l2', '32 dimensions per layer', 'Number of layers'),
              (dims, lambda d: f'diverse_3_{d}_l2', 'Fixed three layers', 'Total dimensions')]
    for axis, (x, key, title, label) in zip(axes, panels, strict=True):
        for model in models:
            axis.plot(x, [100 * macros[model][key(i)]['tpr5'] for i in x], '-o', ms=4, label=MODELS[model])
        axis.set(title=title, xlabel=label, xticks=x, ylim=(0, 100))
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Detection rate at 5% FPR (%)')
    axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(run / 'layers_and_dimensions.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    metadata = read_json(run / 'metadata.json')
    models = metadata.get('models', [])
    if metadata['status'] != 'complete' or set(models) != set(MODELS):
        raise ValueError('Expected a complete five-backbone run')
    config = load_config(run / 'config.yaml')
    rows, comparisons, macros, replay, historic, unavailable = [], [], {}, {}, {}, {}
    for model in MODELS:
        metrics, macros[model], paired, replay[model] = recount(model, run, config['paired_bootstrap_seed'])
        rows.extend(metrics)
        comparisons.extend(paired)
        unavailable[model] = read_json(run / f'{model}_variants.json').get('unavailable', [])
        previous = read_json(resolve_path(config['baseline_runs'][model]) / 'metrics.json')
        fixed = [r for r in previous if r['model'] == model and r['method'] == 'CSRD']
        assert {r['attack'] for r in fixed} == set(CONDITIONS) and len(fixed) == len(CONDITIONS)
        historic[model] = dict(auroc_delta=macros[model][BASE]['auroc'] - float(np.mean([r['auroc_all_generated'] for r in fixed])),
                               tpr5_delta=macros[model][BASE]['tpr5'] - float(np.mean([r['tpr_at_empirical_test_fpr'] for r in fixed])))
    write_csv(run / 'metrics.csv', rows)
    write_csv(run / 'paired_contrasts.csv', comparisons)
    write_csv(run / 'summary.csv', [dict(model=model, key=key, **scores) for model, variants in macros.items()
                                    for key, scores in variants.items()])
    save_json(run / 'verification.json', dict(models=list(macros), metrics=len(rows), paired=len(comparisons),
                                             replay_mismatches=replay, fixed_baseline_vs_archive=historic,
                                             unavailable=unavailable))
    render_figure(run, MODELS, macros)
    header = '| 对照 | ' + ' | '.join(MODELS.values()) + ' | 平均变化 | 提升的模型数 |'
    divider = '|---|' + '---:|' * (len(MODELS) + 2)
    report = ['# CSRD 在五种 MSTAR 分类器上的层数、维数和距离对照', '',
              '五种分类器沿用原权重、每类 64 张训练参考图及四组 PGD/AutoAttack 缓存。按正常训练图确定候选。2 层取原三层中最深的两层，4 或 6 层在原三层上添加。特征更互补的候选为主对照，另测与已有层更接近的候选。',
              '全部输出 AUROC 使用所有正常测试图为负例。低误报检出率在分类正确正常图的 ROC 上控制误报，并在原图判对、扰动后判错的样本上计算。另用 200 张正常验证图单独冻结阈值。表中平均是对各攻击条件或各模型等权平均。',
              '标准 L2 与方差收缩 L2、单位化 L2 各自求共同权重。后两项分别减小低方差坐标的放大、将各层样本向量变为等长。余弦和 L1 使用标准 L2 已求得的共同权重，只对重构结果换一种打分。', '',
              '## 检出率变化，百分点', '', header, divider]
    for label in CONTRASTS:
        entries = [r for r in comparisons if r['contrast'] == label]
        values = [r['tpr5_delta'] for r in entries]
        report.append('| ' + ' | '.join([label, *(f'{100 * v:+.2f}' for v in values), f'{100 * np.mean(values):+.2f}',
                                          str(sum(v > 0 for v in values))]) + ' |')
    report += ['', '## 全部输出 AUROC 变化', '', header, divider]
    for label in CONTRASTS:
        values = [r['auc_delta'] for r in comparisons if r['contrast'] == label]
        report.append('| ' + ' | '.join([label, *(f'{v:+.4f}' for v in values), f'{np.mean(values):+.4f}',
                                          str(sum(v > 0 for v in values))]) + ' |')
    report += ['', '## 距离效果在各层数与维数上的一致性', '',
               '| 距离 | ' + ' | '.join(MODELS.values()) + ' |', '|---|' + '---:|' * len(MODELS)]
    for measure in MEASURES[1:]:
        cells = []
        for model in MODELS:
            variants = macros[model]
            gaps = [values['tpr5'] - variants[key.removesuffix(measure) + 'l2']['tpr5']
                    for key, values in variants.items() if key.endswith('_' + measure)]
            cells.append(f'{sum(v > 0 for v in gaps)}/{len(gaps)}（{100 * np.mean(gaps):+.2f}）')
        report.append('| ' + ' | '.join([measure, *cells]) + ' |')
    report += ['', '每格为改用该距离后检出率上升的层数与维数组合数，括号内为这些组合全部纳入后的平均变化，单位为百分点。']
    for model, cells in unavailable.items():
        for cell in cells:
            limits = '、'.join(f'{path} 最多 {count} 维' for path, count in cell['limits'].items())
            report.append(f'{MODELS[model]} 的 {cell["layers"]} 层 {cell["width"]} 维组合要求每层 {cell["dimension"]} 维，{limits}，该组合不计入。')
    common = set.intersection(*(set(variants) for variants in macros.values())) - {BASE}
    report += ['', '## 跨骨干一致性检查', '',
               f'扫描五种骨干共同可运行的 {len(common)} 个非基线配置。每个配置与同一骨干的基线配对比较。', '',
               '| 评价指标 | 五种骨干均改善的配置数 |', '|---|---:|']
    for field, title in [('tpr1', '1%误报点的检出率'), ('tpr5', '5%误报点的检出率'),
                         ('tpr10', '10%误报点的检出率'), ('auroc', '全部输出 AUROC')]:
        total = sum(all(rows[key][field] > rows[BASE][field] for rows in macros.values()) for key in common)
        report.append(f'| {title} | {total} |')
    report += ['', '结果出炉后检查的一致性候选，格内为检出率变化和按父场景配对的 95% 区间，单位为百分点。', '', header, divider]
    for label in POST_HOC:
        entries = [r for r in comparisons if r['contrast'] == label]
        values = [r['tpr5_delta'] for r in entries]
        detail = [f"{100 * r['tpr5_delta']:+.2f} [{100 * r['tpr5_low']:+.2f}, {100 * r['tpr5_high']:+.2f}]" for r in entries]
        report.append('| ' + ' | '.join([label, *detail, f'{100 * np.mean(values):+.2f}',
                                          str(sum(v > 0 for v in values))]) + ' |')
    report += ['', '样本级配对区间按父场景抽样，条件于已确定的 ROC 工作点。历史缓存已经用于开发比较，结果为多骨干探索性复评。不同骨干共享测试图，五骨干均值仅作描述。', '',
               '[逐条件指标](metrics.csv) · [全部配置均值](summary.csv) · [配对区间](paired_contrasts.csv) · [层数和维数趋势图](layers_and_dimensions.png) · [复核记录](verification.json)', '']
    (run / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    print(f'{len(rows)} metric rows and {len(comparisons)} paired comparisons verified', flush=True)


if __name__ == '__main__':
    main()
