"""Test whether genuine, isolated development labels improve CSRD layer selection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnose import ROOT, MODELS, empirical_rate, read_csv, read_json, write_csv
from equal_budget import prior_run
from report_budget import paired_macro

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_few_label_selection.yaml'


def partitions(cases):
    axis = np.asarray(cases)
    for name, match in {'pgd_to_autoattack': 'pgd_', 'autoattack_to_pgd': 'autoattack_',
                        'low_to_high_budget': '_4_255', 'high_to_low_budget': '_8_255'}.items():
        selected = np.flatnonzero(np.char.find(axis, match) >= 0)
        remaining = np.setdiff1d(np.arange(len(cases)), selected)
        if len(selected) != 2 or len(remaining) != 2:
            raise ValueError(f'Cache conditions do not match {name}')
        yield name, selected, remaining


def sample_scenes(scenes, target, rng):
    unique, ids = np.unique(scenes, return_inverse=True)
    count = np.bincount(ids)
    order = rng.permutation(len(unique))
    take = np.searchsorted(np.cumsum(count[order]), target, side='left') + 1
    return np.flatnonzero(np.isin(ids, order[:take]))


def cutoff(values, rate, kind):
    if kind == 'frozen':
        rank = int(np.ceil((len(values) + 1) * (1 - rate)))
        return np.sort(values)[rank - 1]
    return empirical_rate(values, rate)


def decisions(scores, normal, rate, kind):
    cuts = np.asarray([cutoff(row, rate, kind) for row in normal])
    return scores > cuts[:, None, None]


def average(values, mask):
    return ((values & mask).sum(axis=2) / mask.sum(axis=1)).mean(axis=1)


def best_index(grade, keys):
    return min(range(len(keys)), key=lambda i: (-grade[i], keys[i]))


def simulate(model, source, keys, roles, dev, cal, ev, cases, settings, rates, target):
    ndev, ncal = len(dev), len(cal)
    with np.load(source / f'{model}_evaluation.npz', allow_pickle=False) as data:
        y, p, groups = (data[field] for field in ('labels', 'prediction', 'scenes'))
        folds = [set(groups[ix]) for ix in (dev, cal, ev)]
        if sum(map(len, folds)) != len(set.union(*folds)):
            raise ValueError('A development, calibration and evaluation scene overlaps')
        all_values = np.stack([data[k] for k in keys])
    if all_values.shape != (len(keys), len(cases) + 1, len(dev) + len(cal) + len(ev)):
        raise ValueError('Evaluation archive partition size mismatch')
    success_dev = (p[0, dev] == y[dev]) & (p[1:, dev] != y[dev])
    success_eval = (p[0, ev] == y[ev]) & (p[1:, ev] != y[ev])
    development = all_values[:, :, :ndev]
    calibration = all_values[:, 0, ndev:ndev + ncal]
    evaluation = all_values[:, :, ndev + ncal:]
    learned = {a: decisions(development[:, 1:], development[:, 0], a, 'matched') for a in rates}
    matched = decisions(evaluation, evaluation[:, 0], target, 'matched')
    frozen = decisions(evaluation, calibration, target, 'frozen')
    old = [(role, keys.index(roles[role])) for role in ('auto', 'coarse', 'coarse_fixed')]
    rng = np.random.default_rng(settings['seed'])
    rows, full_pairs = [], []
    for regime, train, test in partitions(cases):
        methods = {'tpr': (target,), 'multifpr': tuple(rates)}
        baseline = old[1][1]
        marked = success_eval[test]
        held = matched[:, 1:][:, test]
        fixed = frozen[:, 1:][:, test]
        tpr = average(held, marked)
        tpr_frozen = average(fixed, marked)
        ratings = np.stack([learned[a][:, train] for a in rates])
        samples = [('all', 0, np.arange(ndev))]
        for size in settings['budgets']:
            samples.extend((str(size), rep, sample_scenes(groups[dev], size, rng)) for rep in range(settings['repeats']))
        for budget, rep, seen in samples:
            eligible = success_dev[train][:, seen]
            if np.any(eligible.sum(axis=1) == 0):
                raise ValueError(f'No successful development outcome for a training condition in {regime}')
            for rule, active_rates in methods.items():
                grades = np.mean([average(ratings[rates.index(rate)][:, :, seen], eligible) for rate in active_rates], axis=0)
                choice = best_index(grades, keys)
                rows.append(dict(model=model, transfer=regime, training='+'.join(np.asarray(cases)[train]),
                                 evaluation='+'.join(np.asarray(cases)[test]), requested=budget, replicate=rep,
                                 development_count=len(seen), min_positive=int(eligible.sum(axis=1).min()), rule=rule,
                                 selected=keys[choice], development_tpr=float(grades[choice]),
                                 held_tpr=float(tpr[choice]), held_frozen_tpr=float(tpr_frozen[choice]),
                                 frozen_fp=int(frozen[choice, 0].sum()),
                                 **{f'base_{role}': float(tpr[idx]) for role, idx in old}))
                if budget == 'all':
                    delta = (held[choice].astype(float) - held[baseline]) * marked
                    interval = paired_macro(delta, marked, groups[ev], settings['seed'])
                    full_pairs.append(dict(model=model, transfer=regime, rule=rule, key=keys[choice],
                                           baseline=keys[baseline], difference=float(tpr[choice] - tpr[baseline]),
                                           low=float(interval[0]), high=float(interval[1])))
    return rows, full_pairs


def report(rows, comparisons):
    results = ['# 用少量真实开发标签选层的迁移对照', '',
               '本实验单独考察允许使用少量已有缓存标签的场景。继续使用 r024 仅由正常图产生并已锁定的候选范围。',
               '先在开发场景按现有识别结果筛成功错判，再按两项同误报检出率均值挑层。'
               '测试按条件整组留出，并使用独立的评价场景。`tpr` 以 5% 为选择工作点，`multifpr` 平均 2.5%、5%、10%。',
               '独立正常图校准的实际误报和检出另存于明细。本轮是已知基准的迁移复评。', '',
               '## 使用全部独立开发图时的跨条件结果', '',
               '| 模型 | 条件迁移 | 旧正常规则（四点） | 少量标签选层 | 差和场景配对 95% 区间（百分点） |',
               '|---|---|---:|---:|---:|']
    for row in rows:
        if row['requested'] != 'all' or row['rule'] != 'tpr':
            continue
        pair = next(p for p in comparisons if (p['model'], p['transfer'], p['rule']) ==
                    (row['model'], row['transfer'], row['rule']))
        results.append(f"| {MODELS[row['model']]} | {row['transfer']} | {row['base_coarse']:.2%} | {row['held_tpr']:.2%} | "
                       f"{100*pair['difference']:+.2f} [{100*pair['low']:+.2f}, {100*pair['high']:+.2f}] |")
    results.extend(['', '## 按场景抽取的不等样本量对照', '',
                    '表中跨模型和迁移方向平均。用场景抽样，再保留成功错判，因此实际成功样本由各条件单独计数。', '',
                    '| 规则 | 开发抽样图数目标 | 平均相对旧规则的差（百分点） | 重复中严格领先比例 |',
                    '|---|---:|---:|---:|'])
    for rule in ('tpr', 'multifpr'):
        for size in dict.fromkeys(r['requested'] for r in rows):
            vals = [r['held_tpr'] - r['base_coarse'] for r in rows if r['rule'] == rule and r['requested'] == size]
            results.append(f'| {rule} | {size} | {100*np.mean(vals):+.2f} | {np.mean(np.asarray(vals) > 1e-10):.2%} |')
    results.extend(['', '- [逐配对和冻阈值结果](trials.csv)', '- [使用完整开发图的各模型区间](paired_full.csv)',
                    '- [输入与选择范围验证](manifest.json)', ''])
    return '\n'.join(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    cfg = prior_run.config(ROOT / args.config)
    source = ROOT / cfg['discovery_run']
    lock = read_json(source / 'locked_before_cache.json')
    if lock['cache_opened']:
        raise ValueError('Candidates were not locked before cache evaluation')
    identities = {}
    for path in (source / 'locked_before_cache.json', source / 'split.json', source / 'evaluation.csv',
                 *(source / f'{m}_evaluation.npz' for m in MODELS)):
        identities[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if identities['locked_before_cache.json'] != read_json(source / 'audit.json')['lock_sha256']:
        raise ValueError('Source selection lock differs')
    fingerprint = hashlib.sha256(json.dumps([identities, cfg, hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],
                                             sort_keys=True).encode('utf-8')).hexdigest()
    out = ROOT / cfg['output_root'] / f'few_label_{fingerprint[:10]}'
    split = read_json(source / 'split.json')
    dev, cal, ev = (np.asarray(split[k]) for k in ('development', 'calibration', 'evaluation'))
    summary = read_csv(source / 'evaluation.csv')
    cases = tuple(dict.fromkeys(row['condition'] for row in summary))
    rows, pairs = [], []
    settings = cfg['few_label']
    for model in MODELS:
        choices = lock['choices'][model][str(settings['width'])]
        fresh, pair = simulate(model, source, sorted(choices['evaluation']), choices, dev, cal, ev, cases,
                               settings, cfg['fpr_sensitivity'], cfg['target_fpr'])
        for result in fresh:
            test = result['evaluation'].split('+')
            references = [r for r in summary if r['model'] == model and r['key'] == result['selected'] and r['condition'] in test]
            if len(references) != len(test):
                raise ValueError('Missing source evaluation row')
            for field, count in (('held_tpr', 'matched_hits'), ('held_frozen_tpr', 'frozen_hits')):
                expected = np.mean([int(r[count]) / int(r['n']) for r in references])
                np.testing.assert_allclose(result[field], expected, rtol=1e-10, atol=1e-10)
        rows.extend(fresh)
        pairs.extend(pair)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'trials.csv', rows)
    write_csv(out / 'paired_full.csv', pairs)
    (out / 'report.md').write_text(report(rows, pairs), encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps(dict(input_sha256=identities, config=cfg, trials=len(rows),
                                                       paired=len(pairs)), indent=2) + '\n', encoding='utf-8')
    print(f'RUN_DIR={out}\n{len(rows)} selection trials with checked held-out metrics', flush=True)


if __name__ == '__main__':
    main()
