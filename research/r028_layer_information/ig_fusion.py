"""Normal-only calibration of independent and shared-constraint CSRD costs."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_ig_fusion.yaml'
NAMES = dict(csrd='原版 CSRD', I='I 单独', G='G 单独', cdf_max='CDF-max（主方案）',
             tail_max='连续尾分数-max', tail_sum='连续尾分数-sum')
MODELS = dict(resnet18='ResNet18', mobilenet_v1='MobileNetV1', vit_tiny_patch16='ViT-Tiny/16',
              swin_t='Swin-T', vgg19='VGG19')


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def partitions(labels, scenes, seed):
    """Match the historical three-fold split exactly; keep acquisition groups apart."""
    def split(ids, count, state):
        for left, right in StratifiedGroupKFold(count, shuffle=True, random_state=state).split(
                ids, labels[ids], scenes[ids]):
            yield ids[left], ids[right]
    for fold, (inner, test) in enumerate(split(np.arange(len(labels)), 3, seed)):
        fit, cal = next(split(inner, 3, seed + 1 + fold))
        parts = (fit, cal, test)
        assert sum(map(len, parts)) == len(labels)
        assert all(not np.intersect1d(scenes[a], scenes[b]).size for a, b in combinations(parts, 2))
        yield parts


def fit_mapping(values, quantiles):
    ordered = np.sort(np.asarray(values, dtype=float))
    unique, start, count = np.unique(ordered, return_index=True, return_counts=True)
    probability = (start + count / 2) / len(ordered)
    knots = -np.log1p(-probability)
    low, high = np.quantile(ordered, quantiles)
    at_low, at_high = np.interp([low, high], unique, knots)
    if high > low:
        slope = (at_high - at_low) / (high - low)
    else:
        slope = 1 / max(float(ordered.std()), abs(float(high)) * 1e-8, 1e-12)
    return dict(ordered=ordered, x=unique, y=knots, high=float(high),
                at_high=float(at_high), slope=float(slope))


def map_values(values, mapping):
    cdf = np.searchsorted(mapping['ordered'], values, side='right') / len(mapping['ordered'])
    body = np.interp(values, mapping['x'], mapping['y'])
    tail = np.where(values > mapping['high'],
                    mapping['at_high'] + mapping['slope'] * (values - mapping['high']), body)
    return cdf, tail


def same_fpr_rule(clean, target):
    """Exact expected false-positive budget with an explicitly randomized tie group."""
    budget = int(np.floor(target * len(clean)))
    boundary = float(np.sort(clean)[len(clean) - budget - 1])
    greater, tied = int((clean > boundary).sum()), int((clean == boundary).sum())
    fraction = (budget - greater) / tied
    assert 0 <= fraction <= 1
    return boundary, float(fraction), budget, tied


def alarms(values, boundary, fraction=0.):
    return (values > boundary).astype(float) + fraction * (values == boundary)


def area(clean, altered):
    return float(roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(altered))], np.r_[clean, altered]))


def metrics(clean, altered, cal, success, alpha):
    boundary, fraction, budget, tied = same_fpr_rule(clean, alpha)
    hit = alarms(altered, boundary, fraction)
    strict = alarms(altered, boundary)
    calibration = calibrate_threshold(cal, alpha)
    tau = calibration['threshold']
    deployed_hit = alarms(altered, np.inf if tau is None else tau)
    deployed_fp = alarms(clean, np.inf if tau is None else tau)
    positives = altered[success]
    row = dict(n_clean=len(clean), n_success=int(success.sum()), n_all=len(altered),
               auroc=area(clean, positives), auroc_all=area(clean, altered),
               matched_fp_expected=float(alarms(clean, boundary, fraction).sum()),
               matched_hits=float(hit[success].sum()), matched_hits_all=float(hit.sum()),
               deterministic_fp=int((clean > boundary).sum()),
               deterministic_hits=int(strict[success].sum()),
               frozen_fp=int(deployed_fp.sum()), frozen_hits=int(deployed_hit[success].sum()),
               frozen_hits_all=int(deployed_hit.sum()), boundary=boundary, tie_fraction=fraction,
               normal_boundary_ties=tied, frozen_threshold=tau, budget=budget)
    np.testing.assert_allclose(row['matched_fp_expected'], budget, rtol=0, atol=1e-10)
    return row, hit * success, deployed_hit * success


def summary(rows, keys):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for key, items in grouped.items():
        sums = {field: sum(r[field] for r in items) for field in (
            'n_clean', 'n_success', 'n_all', 'matched_fp_expected', 'matched_hits', 'matched_hits_all',
            'deterministic_fp', 'deterministic_hits', 'frozen_fp', 'frozen_hits', 'frozen_hits_all')}
        output.append(dict(zip(keys, key), **sums,
            auroc=float(np.mean([r['auroc'] for r in items])),
            auroc_all=float(np.mean([r['auroc_all'] for r in items])),
            tpr=sums['matched_hits'] / sums['n_success'], tpr_all=sums['matched_hits_all'] / sums['n_all'],
            fpr=sums['matched_fp_expected'] / sums['n_clean'],
            deterministic_tpr=sums['deterministic_hits'] / sums['n_success'],
            deterministic_fpr=sums['deterministic_fp'] / sums['n_clean'],
            frozen_tpr=sums['frozen_hits'] / sums['n_success'], frozen_fpr=sums['frozen_fp'] / sums['n_clean'],
            frozen_tpr_all=sums['frozen_hits_all'] / sums['n_all']))
    return output


def model_summary(conditions):
    groups = {}
    for row in conditions:
        groups.setdefault((row['model'], row['seed'], row['method']), []).append(row)
    return [dict(model=m, seed=s, method=method, **{
        k: float(np.mean([r[k] for r in items])) for k in (
            'auroc', 'auroc_all', 'tpr', 'tpr_all', 'fpr', 'deterministic_tpr',
            'deterministic_fpr', 'frozen_tpr', 'frozen_fpr', 'frozen_tpr_all')})
        for (m, s, method), items in groups.items()]


def bootstrap_pairs(model, scenes, success, hits, frozen_hits, settings):
    _, group_ids = np.unique(scenes, return_inverse=True)
    count = int(group_ids.max()) + 1
    draws = np.random.default_rng(settings['bootstrap_seed']).integers(
        count, size=(settings['bootstrap_repeats'], count))
    den = np.stack([np.bincount(group_ids, weights=s, minlength=count) for s in success.values()])
    output = []
    for method, baseline in [(m, b) for b in ('csrd', 'I', 'G') for m in settings['methods']
                             if m != b and (b == 'csrd' or m in ('cdf_max', 'tail_max', 'tail_sum'))]:
        for protocol, collection in [('matched', hits), ('frozen', frozen_hits)]:
            differences, gained, lost = [], 0., 0.
            for condition in settings['conditions']:
                delta = collection[method][condition] - collection[baseline][condition]
                gained += np.maximum(delta, 0).sum()
                lost += np.maximum(-delta, 0).sum()
                differences.append(np.bincount(group_ids, weights=delta, minlength=count))
            num = np.stack(differences)
            samples = (num[:, draws].sum(2) / den[:, draws].sum(2)).mean(0)
            low, high = np.quantile(samples, [.025, .975])
            output.append(dict(model=model, method=method, baseline=baseline, protocol=protocol,
                gain=float(np.mean(num.sum(1) / den.sum(1))), low=float(low), high=float(high),
                gained=float(gained), lost=float(lost)))
    return output


def evaluate_model(model, source, output, settings):
    rows, diagnostics, pair_rows = [], [], []
    with np.load(source / f'{model}_scores.npz', allow_pickle=False) as archive:
        labels, scenes = archive['labels'], archive['scenes']
        conditions = settings['conditions']
        roles = ['normal', *conditions]
        raw = {'csrd': {r: archive[f'shared_{r}'] for r in roles},
               'I': {r: archive[f'independent_{r}'] for r in roles},
               'G': {r: archive[f'constraint_gap_{r}'] for r in roles}}
        for role in roles:
            np.testing.assert_allclose(raw['csrd'][role], raw['I'][role] + raw['G'][role], rtol=0, atol=2e-5)
        success = {c: (archive['normal_pred'] == labels) & (archive[f'{c}_pred'] != labels) for c in conditions}
        for c in conditions:
            np.testing.assert_array_equal(success[c], archive[f'{c}_success'])
        stored = dict(labels=labels, scenes=scenes, **{f'{c}_success': s for c, s in success.items()})
        for seed in settings['split_seeds']:
            collected = {m: {c: np.zeros(len(labels)) for c in conditions} for m in settings['methods']}
            fixed = {m: {c: np.zeros(len(labels)) for c in conditions} for m in settings['methods']}
            locks = []
            for fold, (fit, cal, test) in enumerate(partitions(labels, scenes, seed)):
                staged = {m: dict(data) for m, data in raw.items()}
                mappings = {m: fit_mapping(raw[m]['normal'][fit], settings['tail_quantiles']) for m in ('I', 'G')}
                mapped = {m: {r: map_values(values, mappings[m]) for r, values in raw[m].items()} for m in ('I', 'G')}
                for r in roles:
                    fi, ti = mapped['I'][r]
                    fg, tg = mapped['G'][r]
                    for m, value in [('cdf_max', np.maximum(fi, fg)), ('tail_max', np.maximum(ti, tg)),
                                     ('tail_sum', ti + tg)]:
                        staged.setdefault(m, {})[r] = value
                for component in ('I', 'G'):
                    mapping = mappings[component]
                    stored.update({f's{seed}_f{fold}_{component}_map_{k}': np.asarray(v) for k, v in mapping.items()})
                for role in roles:
                    diagnostics.append(dict(model=model, seed=seed, fold=fold, role=role,
                        count=len(test), cdf_saturation=float((staged['cdf_max'][role][test] == 1).mean())))
                for method in settings['methods']:
                    for r, values in staged[method].items():
                        stored[f's{seed}_f{fold}_{method}_{r}'] = values
                    for condition in conditions:
                        row, hit, frozen_hit = metrics(staged[method]['normal'][test], staged[method][condition][test],
                            staged[method]['normal'][cal], success[condition][test], settings['target_fpr'])
                        rows.append(dict(model=model, seed=seed, fold=fold, method=method, condition=condition, **row))
                        collected[method][condition][test] = hit
                        fixed[method][condition][test] = frozen_hit
                        if seed == settings['split_seeds'][0] and method in ('csrd', 'I', 'G'):
                            old_method = dict(csrd='shared', I='independent', G='constraint_gap')[method]
                            np.testing.assert_array_equal(
                                alarms(staged[method][condition][test], row['boundary']) * success[condition][test],
                                archive[f'{old_method}_{condition}_fold{fold}_hit'])
                locks.append(dict(fold=fold, fit=fit.tolist(), calibration=cal.tolist(), test=test.tolist()))
                stored.update({f's{seed}_f{fold}_{k}_ids': ids for k, ids in [('fit', fit), ('cal', cal), ('test', test)]})
            save_json(output / f'{model}_seed{seed}_splits.json', locks)
            if seed == settings['split_seeds'][0]:
                pair_rows = bootstrap_pairs(model, scenes, success, collected, fixed, settings)
        np.savez_compressed(output / f'{model}_scores.npz', **stored)
    return rows, diagnostics, pair_rows


def verify(output, settings, rows):
    checked = 0
    for model in settings['models']:
        with np.load(output / f'{model}_scores.npz', allow_pickle=False) as data:
            for row in (r for r in rows if r['model'] == model):
                prefix = f"s{row['seed']}_f{row['fold']}_"
                fit, cal, test = [data[f'{prefix}{k}_ids'] for k in ('fit', 'cal', 'test')]
                assert not any(np.intersect1d(data['scenes'][a], data['scenes'][b]).size
                               for a, b in combinations((fit, cal, test), 2))
                clean = data[f"{prefix}{row['method']}_normal"][test]
                changed = data[f"{prefix}{row['method']}_{row['condition']}"][test]
                eligible = data[f"{row['condition']}_success"][test]
                for key, selected in [('auroc', changed[eligible]), ('auroc_all', changed)]:
                    n, m = len(clean), len(selected)
                    rank_auc = (rankdata(np.r_[clean, selected])[n:].sum() - m * (m + 1) / 2) / (n * m)
                    np.testing.assert_allclose(rank_auc, row[key], rtol=0, atol=1e-12)
                boundary = row['boundary']
                fpr_count = (clean > boundary).sum() + row['tie_fraction'] * (clean == boundary).sum()
                np.testing.assert_allclose(fpr_count, np.floor(settings['target_fpr'] * len(test)), atol=1e-12)
                hit_count = (changed[eligible] > boundary).sum() + row['tie_fraction'] * (changed[eligible] == boundary).sum()
                np.testing.assert_allclose(hit_count, row['matched_hits'], atol=1e-12)
                normal_cal = np.sort(data[f"{prefix}{row['method']}_normal"][cal])
                rank = int(np.ceil((len(cal) + 1) * (1 - settings['target_fpr'])))
                tau = normal_cal[rank - 1] if rank <= len(cal) else np.inf
                assert int((clean > tau).sum()) == row['frozen_fp']
                assert int((changed[eligible] > tau).sum()) == row['frozen_hits']
                checked += 1
    save_json(output / 'verification.json', dict(status='passed', fold_rows=checked,
        checks=['independent rank AUROC', 'exact expected FPR budget', 'independent threshold counts',
                'scene disjointness', 'historical baseline alarm replay']))


def report(output, settings, by_model, by_condition, pairs, diagnostics):
    main_seed = settings['split_seeds'][0]
    def result(model, method, seed=main_seed):
        return next(r for r in by_model if r['model'] == model and r['method'] == method and r['seed'] == seed)
    lines = ['# CSRD 的 I、G 分解校准组合结果', '',
        '本轮复用五个冻结分类器、每个 2,425 张配对正常图及四组标准攻击缓存。仅改变分数组合，不改变层、参考图、PCA、分类预测或攻击样本。属于历史缓存上的探索性验证。', '',
        '[预定清单](IG分解校准实验清单.md) · [来源机制结果](机制检验结果.md)', '',
        '## 怎样保证比较公平', '',
        '按 ParentScene 分组三折，每折正常图分别用于分布拟合、最终阈值校准、评价，三者场景不重叠。分布拟合只使用正常图，所有模型采用相同预定组合规则。使用目标 15° 的正常数据，未解决 17° 到 15° 的阈值迁移。', '',
        '原版分数 S=I+G；I 为逐层独立拟合代价，G 为共享约束增加的代价。主方案分别对 I、G 使用右连续经验 CDF，然后取 max。补充 max/sum 采用正常分布的连续负对数尾分数，95% 分位点以上用 80%–95% 分位段斜率延伸，以检查 CDF 饱和的影响。尾部延伸不是已验证的概率模型。', '',
        '下面相同误报率比较在每折允许 floor(5%×正常数) 个期望误报。有并列分数时在阈值并列组内插，保证所有方法的期望误报数相同；属于 ROC 比较，不是独立部署阈值。不随机化的可实现计数另存表中。主划分误报率略低于 5%。成功攻击指原图判对、扰动后判错；正常分母包含全部未攻击图。', '',
        '## 主划分：相同误报预算的成功攻击检出率', '',
        '| 分类器 | 原版 CSRD | I 单独 | G 单独 | CDF-max（主） | 连续尾-max | 连续尾-sum |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in settings['models']:
        lines.append('| ' + ' | '.join([MODELS[model], *[f"{result(model, m)['tpr']:.2%}" for m in settings['methods']]]) + ' |')
    lines += ['', '每个攻击条件跨折累加计数，再对四条件等权平均。三个划分都使用相同样本，不计为新增独立样本。', '',
        '## 主划分：AUROC（成功攻击／全部攻击输出）', '',
        '| 分类器 | 原版 CSRD | I 单独 | G 单独 | CDF-max（主） | 连续尾-max | 连续尾-sum |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in settings['models']:
        lines.append('| ' + ' | '.join([MODELS[model], *[f"{result(model, m)['auroc']:.4f}／{result(model, m)['auroc_all']:.4f}" for m in settings['methods']]]) + ' |')
    lines += ['', 'AUROC 先逐折计算、折间等权平均，再对四条件等权平均。', '',
        '## 与原版的配对差异', '',
        '增益单位为百分点，括号为按父场景重抽 2,000 次的 95% 条件区间。固定本轮模型、变换和阈值，没有重做拟合。', '',
        '| 分类器 | CDF-max（主） | 连续尾-max | 连续尾-sum |', '|---|---:|---:|---:|']
    for model in settings['models']:
        cells = []
        for method in ('cdf_max', 'tail_max', 'tail_sum'):
            r = next(r for r in pairs if r['model'] == model and r['method'] == method
                     and r['baseline'] == 'csrd' and r['protocol'] == 'matched')
            cells.append(f"{r['gain']*100:+.2f} [{r['low']*100:+.2f}, {r['high']*100:+.2f}]")
        lines.append('| ' + ' | '.join([MODELS[model], *cells]) + ' |')
    lines += ['', '补充检验连续尾分数求和是否优于各个单独分量。增益单位与区间定义同上，不能只比较原版而忽略 G 单独就较强的情况。', '',
        '| 分类器 | 连续尾-sum 相对 I | 连续尾-sum 相对 G |', '|---|---:|---:|']
    for model in settings['models']:
        cells = []
        for baseline in ('I', 'G'):
            r = next(r for r in pairs if r['model'] == model and r['method'] == 'tail_sum'
                     and r['baseline'] == baseline and r['protocol'] == 'matched')
            cells.append(f"{r['gain']*100:+.2f} [{r['low']*100:+.2f}, {r['high']*100:+.2f}]")
        lines.append('| ' + ' | '.join([MODELS[model], *cells]) + ' |')
    lines += ['', '## 独立正常校准后的实际结果', '',
        '下面每格为实际正常误报率／成功攻击检出率。阈值不查看评价图，正常误报不会恰好相同，不能只比检出率就判断谁更好。', '',
        '| 分类器 | 原版 CSRD | I 单独 | G 单独 | CDF-max（主） | 连续尾-max | 连续尾-sum |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in settings['models']:
        lines.append('| ' + ' | '.join([MODELS[model], *[f"{result(model, m)['frozen_fpr']:.2%}／{result(model, m)['frozen_tpr']:.2%}"
                                                      for m in settings['methods']]]) + ' |')
    lines += ['', '## 划分敏感性', '',
        '下面为三个预定划分种子相对原版的检出增益，单位为百分点。各列依次为 5721、6721、7721，不能按分类器挑种子。', '',
        '| 分类器 | CDF-max（主） | 连续尾-max | 连续尾-sum |', '|---|---:|---:|---:|']
    for model in settings['models']:
        cells = [' / '.join(f"{100*(result(model, m, s)['tpr']-result(model, 'csrd', s)['tpr']):+.2f}" for s in settings['split_seeds'])
                 for m in ('cdf_max', 'tail_max', 'tail_sum')]
        lines.append('| ' + ' | '.join([MODELS[model], *cells]) + ' |')
    lines += ['', '## 逐攻击条件', '']
    for model in settings['models']:
        lines += [f'### {MODELS[model]}', '',
            '| 攻击条件 | 成功数／全部数 | 原版 CSRD | I | G | CDF-max | 连续尾-max | 连续尾-sum |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for condition in settings['conditions']:
            chosen = [next(r for r in by_condition if r['model'] == model and r['method'] == m
                           and r['seed'] == main_seed and r['condition'] == condition) for m in settings['methods']]
            lines.append('| ' + ' | '.join([condition, f"{chosen[0]['n_success']}/{chosen[0]['n_all']}",
                                             *[f"{r['auroc']:.4f}／{r['tpr']:.2%}" for r in chosen]]) + ' |')
        lines += ['每格 AUROC／相同误报预算检出率。', '']
    lines += ['## 数值离散诊断', '',
        '| 分类器 | 正常图 CDF-max 饱和为 1 | 攻击输出 CDF-max 饱和为 1 |', '|---|---:|---:|']
    for model in settings['models']:
        selected = [r for r in diagnostics if r['model'] == model and r['seed'] == main_seed]
        rate = lambda role: np.average([r['cdf_saturation'] for r in selected if (r['role'] == 'normal') == role],
                                      weights=[r['count'] for r in selected if (r['role'] == 'normal') == role])
        lines.append(f'| {MODELS[model]} | {rate(True):.2%} | {rate(False):.2%} |')
    relative = '../../../' + output.relative_to(resolve_path('.')).as_posix()
    lines += ['', '分布拟合和阈值校准未使用攻击标签。由于这些历史缓存此前参与过方法探索，本轮不能当作独立最终测试，也没有验证自适应攻击。组合需要已有逐层独立代价，不能假定其推理成本与单次共同拟合相同。', '',
        f'[逐折明细]({relative}/metrics.csv) · [逐条件含全部输出指标]({relative}/by_condition.csv) · '
        f'[模型汇总]({relative}/by_model.csv) · [配对区间与增加/丢失]({relative}/paired.csv) · '
        f'[独立复核]({relative}/verification.json)']
    resolve_path('docs/studies/csrd_anchor_improvements/IG分解校准组合结果.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config['ig_fusion']
    source = resolve_path(settings['source_run'])
    output = create_run(config, 'mstar-csrd-ig-fusion')
    print(f'RUN_DIR={output}', flush=True)
    rows, diagnostics, pairs = [], [], []
    try:
        paths = [source / f'{m}_scores.npz' for m in settings['models']]
        paths += [source / 'config.yaml', source / 'metadata.json', source / 'verification.json']
        save_json(output / 'source_manifest.json', {p.relative_to(resolve_path('.')).as_posix(): sha256_file(p) for p in paths})
        for model in settings['models']:
            values = evaluate_model(model, source, output, settings)
            for dest, new in zip((rows, diagnostics, pairs), values, strict=True):
                dest.extend(new)
            print(f'{model}: complete', flush=True)
        by_condition = summary(rows, ('model', 'seed', 'method', 'condition'))
        by_model = model_summary(by_condition)
        for name, values in [('metrics', rows), ('diagnostics', diagnostics), ('paired', pairs),
                             ('by_condition', by_condition), ('by_model', by_model)]:
            write_rows(output / f'{name}.csv', values)
        verify(output, settings, rows)
        report(output, settings, by_model, by_condition, pairs, diagnostics)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', fold_rows=len(rows), verification='passed')
    for model in settings['models']:
        print(model, [(r['method'], round(r['auroc'], 4), round(r['tpr'], 4), round(r['frozen_fpr'], 4))
                      for r in by_model if r['model'] == model and r['seed'] == settings['split_seeds'][0]], flush=True)


if __name__ == '__main__':
    main()
