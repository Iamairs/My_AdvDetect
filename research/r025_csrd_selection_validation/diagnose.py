"""Recount why frozen CSRD choices succeeded or failed using stored scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_selection_validation.yaml'
MODELS = {
    'resnet18': 'ResNet18',
    'mobilenet_v1': 'MobileNetV1',
    'vit_tiny_patch16': 'ViT-Tiny/16',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def empirical_rate(source, fpr):
    return np.sort(source)[len(source) - 1 - int(fpr * len(source))]


def percentile(values, sample):
    return np.searchsorted(np.sort(sample), values, side='right') / len(sample)


def mean(values):
    return float(np.mean(values)) if len(values) else float('nan')


def finalists(normal_rows, metric_rows, model, width, choice, cases):
    selected = choice['auto']
    rivals = list(choice['evaluation'])
    score = {
        key: mean([int(metric_rows[model, key, case]['matched_hits']) /
                   int(metric_rows[model, key, case]['n']) for case in cases]) for key in rivals
    }
    best = min(rivals, key=lambda key: (-score[key], key))
    best_single = min((k for k in rivals if len(choice['evaluation'][k]) == 1),
                      key=lambda key: (-score[key], key))
    rows = []
    for key in rivals:
        if (model, key) not in normal_rows:
            continue  # Some historical or random controls were only evaluated after selection.
        n = normal_rows[model, key]
        rows.append(dict(model=model, width=width, key=key, n_layers=int(n['n_layers']),
                         selected=key == selected, best_tested=key == best, best_single=key == best_single,
                         normal_rule=float(n['proxy_tpr']), second=float(n['runner_reject']),
                         hardest=float(n['hardest_reject']), actual=score[key]))
    return rows, best_single


def diagnose_pair(model, width, selected, compare_role, other, raw, context, rate):
    cases, pred, labels, start = context
    a, b = raw[selected][:, start:], raw[other][:, start:]
    cut_a, cut_b = empirical_rate(a[0], rate), empirical_rate(b[0], rate)
    flags_a, flags_b = a > cut_a, b > cut_b
    normal_only_a = int((flags_a[0] & ~flags_b[0]).sum())
    normal_only_b = int((flags_b[0] & ~flags_a[0]).sum())
    assert normal_only_a == normal_only_b, 'Different nominal budgets from tied scores'
    rows = []
    for i, case in enumerate(cases, start=1):
        take = (pred[0] == labels) & (pred[i] != labels)
        auto, alternative = flags_a[i, take], flags_b[i, take]
        lose = alternative & ~auto
        gain = auto & ~alternative
        p_a, p_b = percentile(a[i, take], a[0]), percentile(b[i, take], b[0])
        rows.append(dict(model=model, width=width, selected=selected, comparator_role=compare_role,
                         comparator=other, case=case, fpr=rate, clean_exchanged=normal_only_a,
                         n=int(take.sum()), auto_hits=int(auto.sum()), comparator_hits=int(alternative.sum()),
                         auto_gains=int(gain.sum()), auto_losses=int(lose.sum()),
                         median_auto_percentile_on_losses=float(np.median(p_a[lose])) if lose.any() else '',
                         median_comparator_percentile_on_losses=float(np.median(p_b[lose])) if lose.any() else ''))
    return rows


def wrong_class_audit(model, width, choice, normal, pred, labels, dev, cases):
    """Compare the clean surrogate class with the cached predicted class for the same image."""
    order = np.argsort(-normal['logits'], axis=1, kind='stable')
    gold = labels[dev]
    assert np.array_equal(order[:, 0], pred[0, dev])
    assert np.array_equal(gold, normal['labels'])
    key_set = dict.fromkeys([choice['auto'], choice['auto_single'], choice['coarse'], choice['coarse_fixed']])
    indices = np.arange(len(dev))
    rows = []
    for key in key_set:
        cube = normal[key]
        masked = cube.copy()
        masked[indices, gold] = np.inf
        easiest = np.argmin(masked, axis=1)
        baseline = cube[indices, order[:, 0]]
        for i, case in enumerate(cases, start=1):
            landed = pred[i, dev]
            use = (order[:, 0] == gold) & (landed != gold)
            indices_case = indices[use]
            deployed_class = cube[indices_case, landed[use]]
            runner_class = cube[indices_case, order[use, 1]]
            ranks = np.argmax(order[use] == landed[use, None], axis=1) + 1
            rows.append(dict(model=model, width=width, key=key, auto=key == choice['auto'], case=case,
                             n=int(use.sum()), second_class_agreement=mean(ranks == 2),
                             top3_class_agreement=mean(ranks <= 3), easiest_class_agreement=mean(landed[use] == easiest[use]),
                             median_actual_class_rank=float(np.median(ranks)),
                             median_actual_class_percentile=float(np.median(percentile(deployed_class, baseline))),
                             median_runner_class_percentile=float(np.median(percentile(runner_class, baseline)))))
    return rows


def markdown(inputs, ranking, pairs, classes, fpr, ci_reference):
    text = [
        '# CSRD 自动选层失效诊断', '',
        f'输入为 `r024` 冻结后的已有分数。输入指纹 `{inputs}`。这是同一批 MSTAR 场景的事后诊断。',
        '阈值敏感性和最好候选比较用于找原因。评价缓存不作为拟部署方法的输入。', '',
        '## 正常代理能否排对候选', '',
        '| 模型 | 维数 | 单块排序相关 | 代理与实测均有记录的组合排序相关 | 自动选择代理 / 实测 | 最好已测单块代理 / 实测 | 该单块在代理中的排名 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for model, title in MODELS.items():
        for width in sorted({r['width'] for r in ranking}):
            group = [r for r in ranking if r['model'] == model and r['width'] == width]
            single = [r for r in group if r['n_layers'] == 1]
            picked = next(r for r in group if r['selected'])
            strongest = next(r for r in group if r['best_single'])
            ranks = 1 + sum(x['normal_rule'] > strongest['normal_rule'] for x in single)
            corr = lambda rows: spearmanr([r['normal_rule'] for r in rows], [r['actual'] for r in rows]).statistic
            text.append(f'| {title} | {width} | {corr(single):+.2f} | {corr(group):+.2f} | '
                        f"{picked['normal_rule']:.1%} / {picked['actual']:.1%} | "
                        f"{strongest['normal_rule']:.1%} / {strongest['actual']:.1%} | {ranks}/{len(single)} |")

    text.extend(['', '## 自动组合换掉了哪些检出', '',
                 f'阈值在每个评分的正常评价分数上对齐到 {fpr:.0%} 误报。增减是四种缓存按条件累计，同一图可能出现多次。',
                 '“漏检样本分位数”先对每个条件计算中位数，再对四个条件求均值。', '',
                 '| 模型 | 维数 | 对照 | 组合新增 | 组合丢掉 | 丢掉样本在组合 / 对照下的分位数 |',
                 '|---|---:|---|---:|---:|---:|'])
    role_name = {'coarse': '旧四点同规则', 'auto_single': '按正常规则得到的单层', 'best_single': '事后最强单层'}
    for model, title in MODELS.items():
        for width in sorted({r['width'] for r in pairs}):
            for role in role_name:
                chunk = [r for r in pairs if (r['model'], r['width'], r['comparator_role'], r['fpr']) ==
                         (model, width, role, fpr)]
                pa, pb = [mean([r[key] for r in chunk if r[key] != '']) for key in
                          ('median_auto_percentile_on_losses', 'median_comparator_percentile_on_losses')]
                text.append(f'| {title} | {width} | {role_name[role]} | {sum(r["auto_gains"] for r in chunk)} | '
                            f'{sum(r["auto_losses"] for r in chunk)} | {pa:.1%} / {pb:.1%} |')

    text.extend(['', '## 原图上的错类代理是否就是缓存中的错判类', '',
                 '只看原图判对、缓存图判错的开发样本，固定为 96 维自动组合。以下为四种缓存条件的范围。', '',
                 '| 模型 | 原图次高类命中比例 | 原图前三类命中比例 | 原图最易拟合错类命中比例 |',
                 '|---|---:|---:|---:|'])
    for model, title in MODELS.items():
        group = [r for r in classes if r['model'] == model and r['width'] == 96 and r['auto']]
        cells = []
        for key in ('second_class_agreement', 'top3_class_agreement', 'easiest_class_agreement'):
            vals = [r[key] for r in group]
            cells.append(f'{min(vals):.1%}–{max(vals):.1%}')
        text.append(f'| {title} | ' + ' | '.join(cells) + ' |')

    text.extend(['', '## 逐场景配对区间', '',
                 '下表重列上一轮预先冻结的旧四点对照，区间按评价场景重采样，单位为百分点。', '',
                 '| 模型 | 维数 | 缓存条件 | 检出差 | 95% 区间 |', '|---|---:|---|---:|---:|'])
    for r in ci_reference:
        text.append(f"| {MODELS[r['model']]} | {r['width']} | {r['condition']} | {100*float(r['tpr_delta']):+.2f} | "
                    f"[{100*float(r['ci_low']):+.2f}, {100*float(r['ci_high']):+.2f}] |")
    return '\n'.join(text + [''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    source = ROOT / config['discovery_run']
    paths = [source / f'{name}_{part}.npz' for name in MODELS for part in ('normal_scores', 'evaluation')]
    paths += [source / name for name in ('locked_before_cache.json', 'split.json', 'audit.json',
                                        'normal_search.csv', 'evaluation.csv', 'paired.csv')]
    files = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    files[args.config] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    files[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode('utf-8')).hexdigest()
    output = ROOT / config['output_root'] / f'diagnosis_{fingerprint[:10]}'
    lock = read_json(source / 'locked_before_cache.json')
    assert not lock['cache_opened']
    assert files[str((source / 'locked_before_cache.json').relative_to(ROOT))] == read_json(source / 'audit.json')['lock_sha256']
    split = read_json(source / 'split.json')
    development = np.asarray(split['development'])
    evaluation = np.asarray(split['evaluation'])
    start = len(development) + len(split['calibration'])

    normal = {(r['model'], r['layers']): r for r in read_csv(source / 'normal_search.csv')}
    scores = read_csv(source / 'evaluation.csv')
    cases = tuple(dict.fromkeys(r['condition'] for r in scores))
    metric = {(r['model'], r['key'], r['condition']): r for r in scores}
    contrasts = [r for r in read_csv(source / 'paired.csv') if r['baseline_role'] == 'coarse']
    ci_index = {(r['model'], r['width'], r['condition']): r for r in contrasts}
    ranking, pairs, classes = [], [], []
    for model in MODELS:
        with np.load(source / f'{model}_evaluation.npz', allow_pickle=False) as raw, \
             np.load(source / f'{model}_normal_scores.npz', allow_pickle=False) as norm:
            predictions, y = raw['prediction'], raw['labels']
            context = (cases, predictions[:, evaluation], y[evaluation], start)
            for w, choice in lock['choices'][model].items():
                rows, best_single = finalists(normal, metric, model, int(w), choice, cases)
                ranking.extend(rows)
                choices = {role: choice[role] for role in ('coarse', 'auto_single')}
                choices['best_single'] = best_single
                for role, alternative in choices.items():
                    for rate in config['fpr_sensitivity']:
                        recount = diagnose_pair(model, int(w), choice['auto'], role, alternative, raw, context, rate)
                        if rate == config['target_fpr'] and role == 'coarse':
                            for row in recount:
                                original = ci_index[model, w, row['case']]
                                assert row['auto_gains'] == int(original['new_hits'])
                                assert row['auto_losses'] == int(original['lost_hits'])
                        pairs.extend(recount)
                classes.extend(wrong_class_audit(model, int(w), choice, norm, predictions, y, development, cases))

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('ranking', ranking), ('decision_flips', pairs), ('wrong_class', classes)]:
        write_csv(output / f'{name}.csv', rows)
    corpus = dict(input_fingerprint=fingerprint, inputs=files, ranking_rows=len(ranking),
                  decision_flip_rows=len(pairs), wrong_class_rows=len(classes), verified_against_r024=len(ci_index))
    (output / 'manifest.json').write_text(json.dumps(corpus, indent=2) + '\n', encoding='utf-8')
    (output / 'report.md').write_text(markdown(fingerprint, ranking, pairs, classes,
                                               config['target_fpr'], contrasts), encoding='utf-8')
    print(f'RUN_DIR={output}', flush=True)
    print({key: value for key, value in corpus.items() if key != 'inputs'}, flush=True)


if __name__ == '__main__':
    main()
