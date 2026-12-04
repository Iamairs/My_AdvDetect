"""Verify equal-budget results and measure the shared-only contribution."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import yaml

from diagnose import MODELS, empirical_rate, read_csv, read_json, write_csv


def auc(normal, altered):
    n, m = len(normal), len(altered)
    return (rankdata(np.r_[normal, altered])[n:].sum() - m * (m + 1) / 2) / (n * m)


def paired_macro(changes, success, scenes, seed):
    _, scene_index = np.unique(scenes, return_inverse=True)
    groups = np.arange(1 + scene_index.max())
    numer = np.stack([np.bincount(scene_index, weights=x, minlength=len(groups)) for x in changes])
    denom = np.stack([np.bincount(scene_index, weights=x, minlength=len(groups)) for x in success])
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(20):
        draws = rng.choice(groups, (100, len(groups)))
        ratios = numer[:, draws].sum(axis=2) / denom[:, draws].sum(axis=2)
        estimates.extend(ratios.mean(axis=0))
    return np.quantile(estimates, [.025, .975])


def recount(value, prediction, labels, alpha):
    ncal = value.shape[1] - len(labels)
    v = value[:, ncal:]
    normal = v[0]
    limit = np.sort(value[0, :ncal])[int(np.ceil((ncal + 1) * (1 - alpha))) - 1]
    align = empirical_rate(normal, alpha)
    if prediction.shape[1] == value.shape[1]:
        prediction = prediction[:, ncal:]
    if prediction.shape != v.shape:
        raise ValueError('Saved prediction and evaluation partitions differ')
    masks = (prediction[0] == labels) & (prediction[1:] != labels)
    rows = []
    for altered, observed in zip(v[1:], masks, strict=True):
        positive = altered[observed]
        rows.append(dict(n_normal=len(normal), n_success=int(observed.sum()), frozen_fp=int((normal > limit).sum()),
                         matched_fp=int((normal > align).sum()), frozen_hits=int((positive > limit).sum()),
                         matched_hits=int((positive > align).sum()), auroc=auc(normal, positive),
                         auroc_all=auc(normal, altered), threshold=limit, matched_threshold=align))
    return rows, masks, v > align, ncal


def shared_ablation(model, arrays, alpha, cases, primary_rows, order):
    old = arrays['baseline_auto']
    components = [arrays[f'diagnostic_component_{block}'] for block in primary_rows['key'].split('/')[1].split('+')]
    independent = np.stack(components).mean(axis=0)
    joint_gap = old - independent
    if joint_gap.min() < -2e-6:
        raise ValueError(f'{model}: shared score smaller than mean independently optimized score')
    masks, hits, ncal = None, {}, len(old[0]) - len(arrays['labels'])
    methods = {'shared_fit': old, 'mean_independent_raw': independent,
               **{key.removeprefix('diagnostic_same_layers_'): arrays[key]
                  for key in arrays.files if key.startswith('diagnostic_same_layers_')}}
    contrasts = []
    for recipe, value in methods.items():
        rows, masks, hit, cutoff = recount(value, arrays['prediction'], arrays['labels'], alpha)
        assert cutoff == ncal
        hits[recipe] = hit
        for case, row in zip(cases, rows, strict=True):
            contrasts.append(dict(model=model, method=recipe, condition=case, **row))

    old_detected = hits['shared_fit'][1:]
    focal = hits['mean_independent_raw'][1:]
    shift = (focal.astype(float) - old_detected) * masks
    bounds = paired_macro(shift, masks, arrays['scenes'], order)
    excess = joint_gap[:, ncal:]
    normal_median = float(np.median(excess[0]))
    normal_only = hits['shared_fit'][0] & ~hits['mean_independent_raw'][0]
    normal_false_alarm = float(np.median(excess[0, normal_only])) if normal_only.any() else None
    gain = focal & ~old_detected & masks
    loss = old_detected & ~focal & masks

    def gap_where(use):
        return float(np.median(excess[1:][use])) if np.any(use) else None

    summary = dict(model=model, max_violation=max(0.0, float(-joint_gap.min())),
                   macro_delta=float((shift.sum(1) / masks.sum(1)).mean()), low=float(bounds[0]), high=float(bounds[1]),
                   gained=int(gain.sum()), lost=int(loss.sum()), median_extra_normal=normal_median,
                   median_extra_shared_only_normal=normal_false_alarm,
                   median_extra_independent_only_positive=gap_where(gain),
                   median_extra_shared_only_positive=gap_where(loss))
    return contrasts, summary


def make_report(trials, metrics, contrasts, summary):
    lines = ['# 自动选层等总维数对照', '',
             '在同一参考库、相同正常图划分及同一总维数下比较。先从正常开发图锁定选层，再读缓存。',
             '评价场景已用于历史分析，因此各结果均为探索性复评。检出列是原图判对且缓存图错判的样本上四种条件的平均。', '',
             '## 控制住层、维数和参考实例后，只换评分', '',
             '逐层独立拟合后取原始分数的平均，与共同权重拟合具有相同的各层维数和正则系数。'
             '两者只相差权重是否绑定。三种标准化评分先把每层分数置于正常图的同一量纲，再融合。', '',
             '| 分类器 | 共享 | 独立原分数平均 | 标准化均值 | 标准化最大 | 平滑最大 | 独立原分数平均相对共享及 95% 配对区间 |',
             '|---|---:|---:|---:|---:|---:|---:|']

    def aggregate(rows):
        return (np.mean([int(r['matched_hits']) / int(r['n_success']) for r in rows]),
                np.mean([float(r['auroc']) for r in rows]),
                np.mean([int(r['frozen_hits']) / int(r['n_success']) for r in rows]))

    for model, name in MODELS.items():
        row = next(x for x in summary if x['model'] == model)
        values = [aggregate([r for r in contrasts if r['model'] == model and r['method'] == method])[0]
                  for method in ('shared_fit', 'mean_independent_raw', 'mean', 'max', 'soft_max')]
        cell = [f'{v:.2%}' for v in values]
        interval = f"{100 * row['macro_delta']:+.2f} [{100 * row['low']:+.2f}, {100 * row['high']:+.2f}]"
        lines.append(f'| {name} | ' + ' | '.join(cell + [interval]) + ' |')

    lines.extend(['', '## 控制住层和参考实例后，只换维数', '',
                  '这里的层是前一实验事后找出的最强 96 维单层，只用于分离压缩效应。', '',
                  '| 分类器 | 层 | 32 维 | 48 维 | 96 维 |', '|---|---|---:|---:|---:|'])
    for model, name in MODELS.items():
        subset = [[r for r in metrics if r['model'] == model and r['method'] == f'diagnostic_anchor_{d}']
                  for d in (32, 48, 96)]
        cell = [f'{aggregate(g)[0]:.2%}' for g in subset]
        lines.append(f"| {name} | {subset[0][0]['key'].split('/')[1]} | " + ' | '.join(cell) + ' |')

    lines.extend(['', '## 只用正常图锁定的自动规则', '',
                  '每类指标取四种缓存平均。共同点是总预算相同，差异是排序目标和最终如何融合。', '',
                  '| 分类器 | 规则 | 层 / 合并方式 | 同误报检出 | AUROC | 独立阈值检出 / 正常误报张数 |',
                  '|---|---|---|---:|---:|---:|'])
    for model, name in MODELS.items():
        relevant = [r for r in metrics if r['model'] == model and not r['method'].startswith('diagnostic')]
        for method in dict.fromkeys(r['method'] for r in relevant):
            rows = [r for r in relevant if r['method'] == method]
            tpr, auroc, frozen = aggregate(rows)
            lines.append(f"| {name} | {method} | {rows[0]['key']} / {rows[0]['recipe']} | "
                         f"{tpr:.2%} | {auroc:.4f} | {frozen:.2%} / {rows[0]['frozen_fp']} |")
    lines.extend(['', f'共 {len(trials):,} 条正常图评分配置，复核 {len(metrics):,} 条缓存指标。', '',
                  '- [逐设置正常选择统计](normal_trials.csv)', '- [逐条件评价结果](evaluation.csv)',
                  '- [同一层组合只换评分](shared_ablation.csv)', '- [配对区间与求解约束验证](independent_check.json)', ''])
    return '\n'.join(lines)


def identity_summary(trials, metrics, lock, contrasts):
    if not contrasts:
        return []

    def avg(rows, hit):
        return np.mean([int(r[hit]) / int(r['n_success']) for r in rows])

    lines = ['', '## 同类正常图的逐层身份对照', '',
             '在开发折内只配同类别、不同场景且分类正确的正常图。复制其中一层，原图类别、其他层和参考库都固定。'
             '每一层轮流替换一次。供体是同组样本的一个置换，所以逐层边际分布完全相同。'
             '独立拟合分数的总体平均在这种置换下不变。单层分数的排序已逐折直接核对。', '',
             '近邻以所有块各自最前 16 维的距离决定，随机对照使用同一批正常图。'
             '按近邻身份 AUROC、随机身份 AUROC，或近邻与错类 AUROC 等权分别选层。', '',
             '| 模型 | 同类配对图数 | 匹配距离 近邻 / 随机 |', '|---|---:|---:|']
    for model, name in MODELS.items():
        pairs = next(r['normal_pairs'] for r in lock['models'][model]['pools'] if 'normal_pairs' in r)
        n = sum(r['rows'] for r in pairs)
        near, far = [sum(r['rows'] * r[f'{rule}_distance'] for r in pairs) / n for rule in ('near', 'random')]
        lines.append(f'| {name} | {n} | {near:.2f} / {far:.2f} |')
    lines.extend(['', '| 模型 | 候选池和规则 | 层 | 正常近邻身份 / 随机身份 AUROC | 冻结阈值检出 / 误报张数 | 同误报检出 | 相对同池旧代理的差及 95% 区间（百分点） |',
                  '|---|---|---|---:|---:|---:|---:|'])
    stats = {(r['model'], r['key']): r for r in trials if r.get('near_auc')}
    for item in contrasts:
        model, method = item['model'], item['method']
        rows = [r for r in metrics if (r['model'], r['method']) == (model, method)]
        key = rows[0]['key']
        proxy = stats[model, key]
        low, high = item['interval']
        lines.append(f"| {MODELS[model]} | {method} | {key} | {float(proxy['near_auc']):.3f} / {float(proxy['random_auc']):.3f} | "
                     f"{avg(rows, 'frozen_hits'):.2%} / {rows[0]['frozen_fp']} | {avg(rows, 'matched_hits'):.2%} | "
                     f"{100*item['delta']:+.2f} [{100*low:+.2f}, {100*high:+.2f}] |")
    return lines


def geometry_report(output, trials, metrics, summaries, sensitivity, identity_pairs, lock):
    headers = ['# 按正常图表示的相似性自动缩小候选范围', '',
               '用正常训练图识别相邻计算块组成的表示阶段。每段取组内代表块，'
               '再按相同的正常错类代理选择层组合。所有方法共用 96 个总维数及同一参考库。', '',
               '## 程序发现的四个候选', '',
               '| 模型 | 候选规则 | 自动发现的位置 | 表示阶段断点 |', '|---|---|---|---|']
    for model, name in MODELS.items():
        for row in lock['models'][model]['pools']:
            candidate = ' / '.join(f'B{x:02}' for x in row['candidates'])
            boundary = ' / '.join(f'B{x:02} 之后' for x in row['boundaries']) or '按深度给定'
            headers.append(f"| {name} | {row['pool']} | {candidate} | {boundary} |")
    headers.extend(['', '## 四种缓存条件平均表现', '',
                    '95% 区间按评价场景配对、自助重采样，与同一模型旧四阶段内的自动方案对比。', '',
                    '| 模型 | 规则 | 层及维数 | 同误报检出 | AUROC | 相对旧四阶段的差及区间（百分点） |',
                    '|---|---|---|---:|---:|---:|'])
    for result in summaries:
        model, method = result['model'], result['method']
        row = [r for r in metrics if r['model'] == model and r['method'] == method]
        key = row[0]['key']
        value = np.mean([int(r['matched_hits']) / int(r['n_success']) for r in row])
        auc = np.mean([float(r['auroc']) for r in row])
        low, high = result['interval']
        diff = f"{100*result['delta']:+.2f} [{100*low:+.2f}, {100*high:+.2f}]"
        headers.append(f'| {MODELS[model]} | {method} | {key} | {value:.2%} | {auc:.4f} | {diff} |')
    headers.extend(['', '## 不同误报工作点及实际报警线', '',
                    '只列预先定义的全局 CKA 均分方案与两个已有基线。匹配误报表用于判断收益是否依赖单一工作点。', '',
                    '| 模型 | 规则 | 正常误报率 2.5% | 5% | 10% | 独立校准阈值检出 / 正常误报张数 |',
                    '|---|---|---:|---:|---:|---:|'])
    for model, name in MODELS.items():
        for method in ('baseline_auto', 'baseline_coarse', 'global_balanced'):
            stats = [r for r in sensitivity if r['model'] == model and r['method'] == method]
            rows = [r for r in metrics if r['model'] == model and r['method'] == method]
            fixed = np.mean([int(r['frozen_hits']) / int(r['n_success']) for r in rows])
            tpr = ' | '.join(f"{r['tpr']:.2%}" for r in stats)
            headers.append(f"| {name} | {method} | {tpr} | {fixed:.2%} / {rows[0]['frozen_fp']} |")
    headers.extend(identity_summary(trials, metrics, lock, identity_pairs))
    headers.extend(['', '- [每种候选组合的正常代理得分](normal_trials.csv)',
                    '- [候选、冻结选择及 CKA](locked_before_cache.json)', '- [逐条件结果](evaluation.csv)', ''])
    (output / 'report.md').write_text('\n'.join(headers), encoding='utf-8')


def verify_transfer(output, cfg, audit, lock):
    from transfer_cifar10 import id_hash, summarize

    assert hashlib.sha256((output / 'normal_trials.csv').read_bytes()).hexdigest() == lock['source_selection_sha256']
    assert audit['detector_split_hashes']['fit'] == lock['fit_indices_sha256']
    assert lock['normal_only']
    metrics = read_csv(output / 'evaluation.csv')
    numbers = {'n_success', 'n_normal', 'frozen_fp', 'matched_fp', 'frozen_hits', 'matched_hits'}
    for row in metrics:
        for key in numbers:
            row[key] = int(row[key])
        row['auroc'] = float(row['auroc'])
    comparisons, identity_pairs = {}, {}
    with np.load(output / 'evaluation.npz', allow_pickle=False) as data:
        ids, labels, predictions = (data[key] for key in ('ids', 'labels', 'prediction'))
        np.testing.assert_array_equal(ids, np.arange(10000))
        assert id_hash(ids) == audit['detector_split_hashes']['test']
        _, _, reference, _ = recount(data['baseline_fixed'], predictions, labels, cfg['target_fpr'])
        for name in lock['rules']:
            evidence = [r for r in metrics if r['method'] == name]
            values, masks, decisions, _ = recount(data[name], predictions, labels, cfg['target_fpr'])
            for record, result in zip(evidence, values, strict=True):
                for key, value in result.items():
                    np.testing.assert_allclose(value, float(record[key]), atol=1e-10, rtol=1e-10)
            change = (decisions[1:].astype(float) - reference[1:]) * masks
            comparisons[name] = dict(delta=float((change.sum(1) / masks.sum(1)).mean()),
                                     interval=paired_macro(change, masks, ids, 201).tolist())
            if '_identity_' in name:
                pool = name.split('_identity_')[0]
                baseline = f'{pool}_balanced'
                _, _, equivalent, _ = recount(data[baseline], predictions, labels, cfg['target_fpr'])
                change = (decisions[1:].astype(float) - equivalent[1:]) * masks
                identity_pairs[name] = dict(baseline=baseline, delta=float((change.sum(1) / masks.sum(1)).mean()),
                                            interval=paired_macro(change, masks, ids, 201).tolist())
    summarize(output, metrics, lock['rules'])
    with (output / 'report.md').open('a', encoding='utf-8') as report:
        report.write('\n## 与固定旧阶段的配对差异\n\n')
        report.write('按测试图索引重采样，两个缓存条件对同一张图保持配对。单位为百分点。\n\n')
        report.write('| 方法 | 检出率差 | 95% 区间 |\n|---|---:|---:|\n')
        for name in ('global_balanced', 'within_class_balanced', 'uniform_balanced', 'baseline_auto'):
            row = comparisons[name]
            low, high = row['interval']
            report.write(f"| {name} | {100*row['delta']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |\n")
        if identity_pairs:
            report.write('\n## 身份代理与同候选池旧代理的配对差异\n\n')
            report.write('| 方法 | 同池旧规则 | 检出率差（百分点） | 95% 区间 |\n|---|---|---:|---:|\n')
            for name, row in identity_pairs.items():
                low, high = row['interval']
                report.write(f"| {name} | {row['baseline']} | {100*row['delta']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |\n")
    extra = {'paired_identity_same_pool': identity_pairs} if identity_pairs else {}
    (output / 'independent_check.json').write_text(json.dumps(dict(checked=len(metrics), paired=comparisons, **extra),
                                                            indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Rechecked {len(metrics)} CIFAR-10 metrics and paired comparisons.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    audit = read_json(output / 'audit.json')
    lock_path = output / 'locked_before_cache.json'
    lock = read_json(lock_path)
    assert hashlib.sha256(lock_path.read_bytes()).hexdigest() == audit['lock_sha256']
    cfg = yaml.safe_load((output / 'config.yaml').read_text(encoding='utf-8'))
    if 'cifar_reference_run' in cfg:
        verify_transfer(output, cfg, audit, lock)
        return
    assert hashlib.sha256((output / 'normal_trials.csv').read_bytes()).hexdigest() == lock['selection_table_sha256']
    alpha = cfg['target_fpr']
    trials, metrics = [read_csv(output / f'{name}.csv') for name in ('normal_trials', 'evaluation')]
    assert len(trials) == audit['normal_trials'] and len(metrics) == audit['evaluation_rows']
    geometry = 'geometry' in cfg
    contrasts, summaries, sensitivity, identity_pairs = [], [], [], []
    for seed, model in enumerate(MODELS, start=180):
        raw = [r for r in metrics if r['model'] == model]
        with np.load(output / f'{model}_evaluation.npz', allow_pickle=False) as data:
            if geometry:
                _, _, reference, _ = recount(data['baseline_coarse'], data['prediction'], data['labels'], alpha)
            for method in dict.fromkeys(r['method'] for r in raw):
                rows = [r for r in raw if r['method'] == method]
                recount_rows, masks, hit, _ = recount(data[method], data['prediction'], data['labels'], alpha)
                for measured, row in zip(recount_rows, rows, strict=True):
                    for key, value in measured.items():
                        np.testing.assert_allclose(value, float(row[key]), atol=1e-10, rtol=1e-10)
                if geometry:
                    change = (hit[1:].astype(float) - reference[1:]) * masks
                    delta = float((change.sum(axis=1) / masks.sum(axis=1)).mean())
                    bounds = paired_macro(change, masks, data['scenes'], seed)
                    summaries.append(dict(model=model, method=method, delta=delta, interval=bounds.tolist()))
                    if '_identity_' in method:
                        pool = method.split('_identity_')[0]
                        baseline_name = f'{pool}_balanced'
                        _, _, same_pool, _ = recount(data[baseline_name], data['prediction'], data['labels'], alpha)
                        within = (hit[1:].astype(float) - same_pool[1:]) * masks
                        interval = paired_macro(within, masks, data['scenes'], seed)
                        identity_pairs.append(dict(model=model, method=method, baseline=baseline_name,
                                                   delta=float((within.sum(1) / masks.sum(1)).mean()),
                                                   interval=interval.tolist()))
                    if method in ('baseline_auto', 'baseline_coarse', 'global_balanced'):
                        for rate in cfg['fpr_sensitivity']:
                            recomputed, _, _, _ = recount(data[method], data['prediction'], data['labels'], rate)
                            tpr = np.mean([r['matched_hits'] / r['n_success'] for r in recomputed])
                            sensitivity.append(dict(model=model, method=method, rate=rate, tpr=float(tpr)))
            if geometry:
                for matrix in lock['models'][model]['alignment'].values():
                    alignment = np.asarray(matrix)
                    np.testing.assert_allclose(alignment, alignment.T, atol=1e-10, rtol=1e-10)
                    np.testing.assert_allclose(np.diag(alignment), 1, atol=1e-10, rtol=1e-10)
                continue
            baselines = [r for r in raw if r['method'] == 'baseline_auto']
            new_rows, summary = shared_ablation(model, data, alpha,
                                                [r['condition'] for r in baselines], baselines[0], seed)
            contrasts.extend(new_rows)
            summaries.append(summary)
    if geometry:
        geometry_report(output, trials, metrics, summaries, sensitivity, identity_pairs, lock)
    else:
        write_csv(output / 'shared_ablation.csv', contrasts)
        (output / 'report.md').write_text(make_report(trials, metrics, contrasts, summaries), encoding='utf-8')
    field = 'paired_geometry' if geometry else 'shared_gap'
    extra = {'paired_identity_same_pool': identity_pairs} if identity_pairs else {}
    (output / 'independent_check.json').write_text(json.dumps(dict(checked=len(metrics), **{field: summaries}, **extra),
                                                             indent=2, allow_nan=False) + '\n', encoding='utf-8')
    detail = 'CKA matrices are symmetric and self-normalized.' if geometry else 'Shared-score inequality confirmed.'
    print(f'Rechecked {len(metrics)} metrics. {detail}', flush=True)


if __name__ == '__main__':
    main()
