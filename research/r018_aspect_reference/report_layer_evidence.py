"""Build figures and independently recount detection decisions from saved scores."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
import yaml


MODELS = ('resnet18', 'mobilenet_v1', 'vit_tiny_patch16')
CASES = ('pgd_4_255', 'pgd_8_255', 'autoattack_4_255', 'autoattack_8_255')
LABELS = {'resnet18': 'ResNet18', 'mobilenet_v1': 'MobileNetV1', 'vit_tiny_patch16': 'ViT-Tiny/16',
          'pgd_4_255': 'PGD 4/255', 'pgd_8_255': 'PGD 8/255',
          'autoattack_4_255': 'AutoAttack 4/255', 'autoattack_8_255': 'AutoAttack 8/255'}


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def auc(normal, positive):
    x = rankdata(np.r_[normal, positive])
    n, m = len(normal), len(positive)
    return (x[n:].sum() - m*(m+1)/2)/(n*m)


def common_cohort(run):
    metrics = ('pca_l2_log_ratio95', 'raw_cosine_log_ratio95')
    result = []
    for case in CASES:
        by_model = {}
        for model in MODELS:
            with np.load(run/f'{model}_evidence.npz', allow_pickle=False) as data:
                by_model[model] = {metric: (data[f'{metric}__{case}__ids'], data[f'{metric}__{case}__ranks'])
                                   for metric in metrics}
        common = set.intersection(*(set(by_model[model][metrics[0]][0]) for model in MODELS))
        for model in MODELS:
            for metric in metrics:
                ids, ranks = by_model[model][metric]
                rows = ranks[np.isin(ids, sorted(common))]
                result.append(dict(model=model, condition=case, metric=metric, n=len(rows),
                                   stage4_closer=float((rows[:, 3] < rows[:, 0]).mean()),
                                   mean_change=float((rows[:, 3] - rows[:, 0]).mean())))
    with (run/'common_cohort.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def verify(run, measurements, comparisons, geometry):
    split = json.loads((run/'split.json').read_text(encoding='utf-8'))
    fpr = yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))['target_fpr']
    cal, evaluation = (np.asarray(split[key]) for key in ('calibration', 'evaluation'))
    labels = lambda row: (row['model'], row['condition'])
    grouped = {(m, c): [r for r in measurements if labels(r) == (m, c)] for m in MODELS for c in CASES}
    recounts = 0
    for model in MODELS:
        with np.load(run/f'{model}_evidence.npz', allow_pickle=False) as data:
            truth = data['label']
            scenes = data['scene']
            assert not set(scenes[cal]) & set(scenes[evaluation])
            original_correct = data['test__prediction'] == truth
            for case in CASES:
                ids = evaluation[original_correct[evaluation] & (data[f'{case}__prediction'][evaluation] != truth[evaluation])]
                assert np.array_equal(ids, data[f'pca_l2__{case}__ids'])
                assert np.array_equal(ids, data[f'raw_cosine__{case}__ids'])
                rank = {metric: data[f'{metric}__{case}__ranks'] for metric in
                        ('pca_l2', 'raw_cosine', 'pca_l2_log_ratio95', 'raw_cosine_log_ratio95')}
                for metric, values in rank.items():
                    row = geometry[model, case, metric]
                    assert len(values) == int(row['n'])
                    assert np.isclose(float(row['stage4_closer']), (values[:, 3] < values[:, 0]).mean())
                    assert np.isclose(float(row['strict_decrease']), (np.diff(values[:, :4], axis=1) < 0).all(1).mean())
                matched = {}
                for row in grouped[model, case]:
                    method = row['method']
                    normal = data[f'test__{method}']
                    scores = data[f'{case}__{method}']
                    cutoff = np.sort(normal[evaluation])[::-1][int(np.floor(fpr * len(evaluation)))]
                    assert np.isclose(auc(normal[evaluation], scores[ids]), float(row['auroc']), atol=1e-12)
                    assert np.isclose(auc(normal[evaluation], scores[evaluation]), float(row['auroc_all']), atol=1e-12)
                    assert (normal[evaluation] > float(row['threshold'])).sum() == int(row['false_positives'])
                    assert (scores[ids] > float(row['threshold'])).sum() == int(row['hits'])
                    matched[method] = scores[ids] > cutoff
                    assert matched[method].sum() == int(row['matched_hits'])
                    recounts += 1
                for row in (r for r in comparisons if labels(r) == (model, case)):
                    a, b = (matched[row[key]] for key in ('baseline','candidate'))
                    assert int(row['gained']) == (b & ~a).sum() and int(row['lost']) == (a & ~b).sum()
            for case, correct in [('natural_correct', True), ('natural_misclassified', False)]:
                ids = evaluation[original_correct[evaluation] == correct]
                for metric in ('pca_l2', 'raw_cosine', 'pca_l2_log_ratio95', 'raw_cosine_log_ratio95'):
                    assert np.array_equal(ids, data[f'{metric}__{case}__ids'])
                    ranks = data[f'{metric}__{case}__ranks']
                    assert np.isclose(float(geometry[model, case, metric]['stage4_closer']), (ranks[:, 3] < ranks[:, 0]).mean())
    (run/'independent_check.json').write_text(json.dumps({'status':'passed','scoring_recounts':recounts,
        'paired_recounts':len(comparisons),'geometry_recounts':len(geometry)}, indent=2)+'\n', encoding='utf-8')
    return len(cal), len(evaluation)


def figures(run, geo, paired):
    fig, axs = plt.subplots(3, 4, figsize=(13.3, 7.9), sharex=True, sharey=True)
    stages = ('stage1','stage2','stage3','stage4','head')
    for i, model in enumerate(MODELS):
        for j, case in enumerate(CASES):
            ax = axs[i,j]
            pca = geo[model, case, 'pca_l2']
            cosine = geo[model, case, 'raw_cosine']
            ax.plot(stages, [float(pca[s])*100 for s in stages], 'o-', color='#0a5d7b', label='Cached output · PCA distance')
            ax.plot(stages, [float(cosine[s])*100 for s in stages], 's-', color='#ca5b27', label='Cached output · cosine distance')
            ax.plot(stages, [float(pca[f'{s}_clean_wrong_class'])*100 for s in stages], 'o--', color='#829399',
                    alpha=.75, label='Paired clean input · PCA distance')
            ax.set_ylim(0, 103)
            ax.grid(axis='y', alpha=.18)
            ax.set_xticks(range(5), ['1','2','3','4','Head'])
            if i == 0:
                ax.set_title(LABELS[case])
            if j == 0:
                ax.set_ylabel(LABELS[model])
    handles, descriptions = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, descriptions, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Distance to the predicted wrong class by stage\nPercentile among clean members of that class · lower is closer', fontsize=14)
    fig.tight_layout(rect=(0,.07,1,.91))
    fig.savefig(run/'wrong_class_by_layer.png', dpi=200, facecolor='white')
    plt.close(fig)

    fig, axs = plt.subplots(3, 4, figsize=(13.3, 7.9), sharex=True, sharey=True)
    for i, model in enumerate(MODELS):
        for j, case in enumerate(CASES):
            ax = axs[i,j]
            pca = geo[model, case, 'pca_l2_log_ratio95']
            cosine = geo[model, case, 'raw_cosine_log_ratio95']
            natural = geo[model, 'natural_misclassified', 'pca_l2_log_ratio95']
            ax.axhline(1, color='#b6b7b9', lw=.8)
            ax.plot(stages, [np.exp(float(pca[s])) for s in stages], 'o-', color='#0a5d7b', label='Cached output · PCA distance')
            ax.plot(stages, [np.exp(float(cosine[s])) for s in stages], 's-', color='#ca5b27', label='Cached output · cosine distance')
            ax.plot(stages, [np.exp(float(natural[s])) for s in stages], 'o--', color='#829399',
                    alpha=.75, label='Naturally misclassified · PCA distance')
            ax.grid(axis='y', alpha=.18)
            ax.set_yscale('log')
            ax.set_xticks(range(5), ['1','2','3','4','Head'])
            if i == 0:
                ax.set_title(LABELS[case])
            if j == 0:
                ax.set_ylabel(LABELS[model])
    handles, descriptions = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, descriptions, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Distance to the predicted wrong class by stage\nRatio to the normal 95th percentile · 1 marks the normal cutoff', fontsize=14)
    fig.tight_layout(rect=(0,.07,1,.91))
    fig.savefig(run/'wrong_class_distance_ratio.png', dpi=200, facecolor='white')
    plt.close(fig)

    pick = [('L4','L24_independent'), ('L4_own','L24_shared'), ('L4_own','L24_shared_total32'),
            ('L24_independent','L24_shared'), ('L24_shuffled','L24_shared')]
    values = np.asarray([[100*float(paired[m,c,a,b]['delta']) for a,b in pick] for m in MODELS for c in CASES])
    cap = max(1, np.abs(values).max())
    fig, ax = plt.subplots(figsize=(10, 7.2), layout='constrained')
    image = ax.imshow(values, cmap='RdBu', vmin=-cap, vmax=cap, aspect='auto')
    ax.set_xticks(range(len(pick)), ['Independent 2+4\nvs fixed L4','Shared 2+4\nvs reselected L4',
                                   'Shared 2+4, 32D\nvs reselected L4','Shared vs\nindependent 2+4',
                                   'Aligned vs\nshuffled 2+4'])
    ax.set_yticks(range(12), [f'{LABELS[m]}  ·  {LABELS[c]}' for m in MODELS for c in CASES])
    for (i,j), val in np.ndenumerate(values):
        ax.text(j, i, f'{val:+.2f}', ha='center', va='center', color='white' if abs(val) > cap*.6 else '#21252c')
    for y in (3.5, 7.5):
        ax.axhline(y, color='white', linewidth=2)
    fig.colorbar(image, ax=ax, label='Change in detected fraction (percentage points)', shrink=.8)
    ax.set_title('Detector ablations at matched empirical normal false alarms')
    fig.savefig(run/'matched_detection_deltas.png', dpi=200, facecolor='white')
    plt.close(fig)


def report(run, geo, measured, pairs, total_cal, total_test):
    fmt = lambda value: f'{float(value):.1%}'
    lines = ['# MSTAR v3 多层特征与错判证据', '',
             f'用 3 个匹配的分类器和 12 组缓存。15° 正常校准 {total_cal} 张，15° 独立评价 {total_test} 张，按 ParentScene 互斥。下表攻击侧只统计原图正确、该组缓存被错判的图。各条件复用原图。', '',
             '## 错判图是否在后层更接近错误类别', '',
             '和预测错误类别的训练参考比较，每层取最近 5 张训练图的平均距离。以独立正常同类图的距离分布换成分位数，分位数越低代表和错误类别的正常分布越接近。阶段 4 与阶段 1 分位变化的区间用配对场景 bootstrap。', '',
             '| 分类器 | 条件 | 错判数 | PCA 距离 L1/L2/L3/L4 分位中位数 | L4 比 L1 更像错误类（PCA / 余弦） | PCA 四层严格逐层下降 | PCA L4−L1 平均分位差 [95% 区间] |',
             '|---|---|---:|---|---:|---:|---:|']
    for model in MODELS:
        for case in CASES:
            r, b = (geo[model, case, metric] for metric in ('pca_l2','raw_cosine'))
            stages = ' / '.join(fmt(r[f'stage{i}']) for i in range(1, 5))
            interval = f"{100*float(r['mean_change']):+.1f} [{100*float(r['low']):+.1f}, {100*float(r['high']):+.1f}]"
            lines.append(f"| {LABELS[model]} | {LABELS[case]} | {r['n']} | {stages} | {fmt(r['stage4_closer'])} / {fmt(b['stage4_closer'])} | {fmt(r['strict_decrease'])} | {interval} |")
    lines += ['', '![错判类距离分位](wrong_class_by_layer.png)', '',
              '### 处理分位数上限与自然错判对照', '',
              '正常分位数在所有校准距离都小于待测距离时停在 100%。补充比较实际距离除以正常距离第 95 分位的倍数，并使用倍数的自然对数做配对比较。ViT 的阶段值来自空间 token，Head 来自分类头的实际输入。', '',
              '| 分类器 | 条件 | 样本数 | PCA L1 / L4 中位倍数 | L4 比 L1 更近（PCA / 余弦） | PCA 四层严格逐层下降 |',
              '|---|---|---:|---:|---:|---:|']
    for model in MODELS:
        for case in (*CASES,'natural_misclassified','natural_correct'):
            r, b = (geo[model,case,m] for m in ('pca_l2_log_ratio95','raw_cosine_log_ratio95'))
            name = LABELS.get(case, '自然错判' if case == 'natural_misclassified' else '正常判对')
            scales = ' / '.join(f"{np.exp(float(r[f'stage{i}'])):.2f}×" for i in (1,4))
            lines.append(f"| {LABELS[model]} | {name} | {r['n']} | {scales} | {fmt(r['stage4_closer'])} / {fmt(b['stage4_closer'])} | {fmt(r['strict_decrease'])} |")
    lines += ['', '![错判类距离倍数](wrong_class_distance_ratio.png)', '', '## 多层检测与共享约束的作用', '',
              '在同一批正常评价图的经验 ROC 上对齐误报数。实际使用的阈值由独立正常校准集单独确定，冻结阈值的实测误报与检出保存在 detection.csv。一条阈值用于该分类器和检测器的四个条件。', '',
              '单层最高检出是事后描述，用于说明只与末层比较可能高估多层的收益。', '',
              '| 分类器 | 条件 | L4 自选 | 单层最高检出 | L2+4 独立 | L2+4 共享 | L2+4 等总维度共享 | L2+3+4 共享 | 共享比独立新增 / 丢失 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for case in CASES:
            val = [measured[model, case, method] for method in ('L4_own','L24_independent','L24_shared','L24_shared_total32','L234_shared')]
            best = max((measured[model,case,f'L{i}_own'] for i in range(1,5)), key=lambda r:int(r['matched_hits']))
            change = pairs[model,case,'L24_independent','L24_shared']
            cells = [f"{r['matched_hits']}/{r['n_success']}" for r in val]
            cells.insert(1, f"{best['matched_hits']}（{best['method'].split('_')[0]}）")
            cells = ' | '.join(cells)
            lines.append(f"| {LABELS[model]} | {LABELS[case]} | {cells} | {change['gained']} / {change['lost']} |")
    lines += ['', '主要消融固定每类 32 张训练参考图，在同一参考身份上比较独立和共享拟合。单层自选对照允许按自己的层重选 32 个 medoid。身份置换对照保留各层参考分布并打乱图像身份对应。', '',
              '![同误报率消融](matched_detection_deltas.png)', '',
              '### 分类头单独检测及相同总特征维数', '',
              '单层每组都允许自选 32 张参考图，包括实际输入分类头的向量。各维度只比较存在该维度的单层。三层总 32 维对照使用 11、10、11 维，保持层等权。这里的单层最优属于事后上界。', '',
              '| 分类器 | 条件 | Head32 | 单层最高 32D | 三层 32D | 单层最高 64D | 两层 64D | 单层最高 96D | 三层 96D |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for case in CASES:
            items = [(method, row) for (net, setting, method), row in measured.items() if (net, setting) == (model, case)]
            hits = lambda method: measured[model, case, method]['matched_hits']
            def best(suffix):
                method, row = max((elem for elem in items if elem[0].endswith(suffix)), key=lambda elem:int(elem[1]['matched_hits']))
                return f"{row['matched_hits']}（{method.split('_')[0]}）"
            values = [hits('head_own'), best('_own'), hits('L234_shared_total32'), best('_own64'),
                      hits('L24_shared'), best('_own96'), hits('L234_shared')]
            lines.append(f"| {LABELS[model]} | {LABELS[case]} | {' | '.join(values)} |")
    lines += ['', '## 产物', '', '- [逐层几何指标](geometry.csv)', '- [检测指标与两种校准](detection.csv)',
              '- [三个模型均成功的公共原图子集](common_cohort.csv)',
              '- [逐样本比较和场景区间](paired.csv)', '- [输入和求解核验](verification.json)',
              '- [独立指标复算](independent_check.json)', '',
              '缓存条件覆盖标准图像域评价。各组重用同一批图，汇总时按条件描述，置信区间来自各条件内部的配对场景重采样。']
    (run/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run
    raw = {stem: read_rows(run/f'{stem}.csv') for stem in ('geometry', 'detection', 'paired')}
    index = lambda rows, fields: {tuple(row[key] for key in fields):row for row in rows}
    geo = index(raw['geometry'], ('model', 'condition', 'metric'))
    measured = index(raw['detection'], ('model', 'condition', 'method'))
    pairs = index(raw['paired'], ('model', 'condition', 'baseline', 'candidate'))
    sizes = verify(run, raw['detection'], raw['paired'], geo)
    common_cohort(run)
    figures(run, geo, pairs)
    report(run, geo, measured, pairs, *sizes)
    print(f'{len(measured)} detector results independently verified')


if __name__ == '__main__':
    main()
