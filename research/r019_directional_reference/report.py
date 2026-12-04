"""Independently recount the directional-reference study and render its report."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import rankdata
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/r018_aspect_reference'))
from layer_evidence import CASES, MODELS, read

MODEL = dict(zip(MODELS, ('ResNet18', 'MobileNetV1', 'ViT-Tiny/16'), strict=True))
CONDITION = dict(zip(CASES, ('PGD 4/255', 'PGD 8/255', 'AutoAttack 4/255', 'AutoAttack 8/255'), strict=True))
PRIMARY_BASELINES = ('single64', 'shared64', 'shared_same_pair', 'shared96')
MECHANISM = ('deep32_same_pair', 'excess_only', 'independent_same_pair', 'reverse_same_pair', 'shuffled_same_pair')
LABEL = dict(single64='最强单层 64 维', shared64='最强共享双层 64 维',
             shared_same_pair='同层对共享拟合', shared96='上轮三层共享 96 维',
             deep32_same_pair='仅深层 32 维', excess_only='只用浅层增加项',
             independent_same_pair='同层对独立拟合', reverse_same_pair='同层对反向',
             shuffled_same_pair='同层对打乱身份')


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def count_auc(clean, altered):
    ranks = rankdata(np.r_[clean, altered])
    n, m = len(clean), len(altered)
    return (ranks[n:].sum()-m*(m+1)/2)/(n*m)


def verify(out, metrics, paired, angles, audit, cfg):
    split = {k: np.array(v) for k, v in read(out / 'split.json').items()}
    ev, cal, dev = [split[k] for k in ('evaluation', 'calibration', 'development')]
    rate = cfg['target_fpr']
    m_lookup = {(r['model'], r['condition'], r['role']): r for r in metrics}
    checks = dict(metrics=0, paired=0, angles=0)
    for model in MODELS:
        roles = audit[model]['roles']
        with np.load(out / f'{model}.npz', allow_pickle=False) as data:
            cp, truth = data['predictions'][0], data['labels']
            scene_sets = [set(data['scenes'][ids]) for ids in (dev, cal, ev)]
            assert len(set.union(*scene_sets)) == sum(map(len, scene_sets))
            for role, name in roles.items():
                score = data[name]
                clean = score[0, ev]
                sorted_cal = np.sort(score[0, cal])
                frozen = sorted_cal[int(np.ceil((len(cal)+1)*(1-rate)))-1]
                matched = np.sort(clean)[-1-int(rate*len(clean))]
                for i, case in enumerate(CASES, 1):
                    row = m_lookup[model, case, role]
                    pred = data['predictions'][i]
                    ids = ev[(cp[ev] == truth[ev]) & (pred[ev] != truth[ev])]
                    attack = score[i, ids]
                    assert np.isclose(count_auc(clean, attack), float(row['auroc']))
                    assert np.isclose(count_auc(clean, score[i, ev]), float(row['auroc_all']))
                    for typ, cut in (('frozen', frozen), ('matched', matched)):
                        assert np.isclose(cut, float(row[f'{typ}_threshold']))
                        assert np.count_nonzero(clean > cut) == int(row[f'{typ}_fp'])
                        assert np.count_nonzero(attack > cut) == int(row[f'{typ}_hit'])
                    checks['metrics'] += 1
            for r in [p for p in paired if p['model'] == model]:
                case, typ, baseline = r['condition'], r['threshold_type'], r['baseline']
                index = CASES.index(case) + 1
                pair_ids = ev[(cp[ev] == truth[ev]) & (data['predictions'][index, ev] != truth[ev])]
                flags = []
                for role in ('directional', baseline):
                    values = data[roles[role]]
                    cut = float(m_lookup[model, case, role][f'{typ}_threshold'])
                    flags.append((values[index, pair_ids] > cut, values[0, ev] > cut))
                (aa, ac), (ba, bc) = flags
                for column, suffix, ids in (
                    ('gained', 'new_hits', pair_ids[aa & ~ba]), ('lost', 'lost_hits', pair_ids[ba & ~aa]),
                    ('new_fp', 'new_false_positives', ev[ac & ~bc]),
                    ('fixed_fp', 'fixed_false_positives', ev[bc & ~ac]),
                ):
                    assert int(r[column]) == len(ids)
                    assert np.array_equal(ids, data[f'{case}__{typ}__{baseline}__{suffix}'])
                checks['paired'] += 1
            for r in [a for a in angles if a['model'] == model]:
                var = 'test_azimuth' if r['attribute'] == 'target_az' else 'reference_azimuth_gap'
                angle = data[var][ev]
                take = (angle >= float(r['lo'])) & (angle < float(r['hi']))
                if r['cohort'] == 'clean_correct':
                    take &= cp[ev] == truth[ev]
                cut = float(m_lookup[model, CASES[0], r['role']][f"{r['threshold_type']}_threshold"])
                assert int(r['n']) == take.sum()
                assert int(r['fp']) == np.count_nonzero(data[roles[r['role']]][0, ev[take]] > cut)
                checks['angles'] += 1
    assert checks == dict(metrics=len(metrics), paired=len(paired), angles=len(angles))
    (out / 'independent_check.json').write_text(json.dumps({'status': 'passed', **checks}, indent=2)+'\n', encoding='utf-8')
    return split, m_lookup


def summarize_pairs(paired, mode, baseline):
    selected = [r for r in paired if r['threshold_type'] == mode and r['baseline'] == baseline]
    changes = np.array([float(r['delta']) for r in selected])
    return ((changes > 0).sum(), (changes == 0).sum(), (changes < 0).sum(),
            changes.mean()*100, sum(float(r['ci_low']) > 0 for r in selected),
            sum(float(r['ci_high']) < 0 for r in selected))


def plot(out, paired):
    parts = [(baseline, {(p['model'], p['condition']): 100*float(p['delta']) for p in paired
                         if p['threshold_type'] == 'matched' and p['baseline'] == baseline})
             for baseline in ('single64', 'shared64', 'shuffled_same_pair')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    extent = max(abs(value) for _, part in parts for value in part.values())
    titles = ('vs best single layer', 'vs best shared pair', 'vs shuffled identities')
    for ax, (baseline, part), title in zip(axes, parts, titles, strict=True):
        matrix = np.array([[part[m, c] for c in CASES] for m in MODELS])
        image = ax.imshow(matrix, vmin=-extent, vmax=extent, cmap='RdBu', aspect='auto')
        ax.set_title(title)
        ax.set_xticks(range(4), ('PGD 4', 'PGD 8', 'AA 4', 'AA 8'), rotation=35, ha='right')
        ax.set_yticks(range(3), list(MODEL.values()))
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f'{value:+.1f}', ha='center', va='center',
                    color='white' if abs(value) > .58*extent else '#172a39', fontsize=10)
    fig.suptitle('MSTAR v3  |  Shallow-to-deep change in detection at 5% false alarms', fontsize=14)
    fig.subplots_adjust(left=.115, right=.9, top=.79, bottom=.19, wspace=.19)
    fig.colorbar(image, cax=fig.add_axes((.92, .25, .012, .47)), label='Percentage points')
    fig.savefig(out / 'paired_detection.png', dpi=180, facecolor='white')
    plt.close(fig)


def examples(out, cfg, m_lookup, audit):
    base, cache = ROOT / cfg['dataset'], ROOT / cfg['cache']
    binding = read(cache / 'inputs.json')
    paths = [p['path'] for p in binding['samples']]
    classes = binding['class_names']
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 8.5))
    for i, name in enumerate(MODELS):
        case = CASES[0]
        with np.load(out / f'{name}.npz', allow_pickle=False) as data:
            row_d = m_lookup[name, case, 'directional']
            row_b = m_lookup[name, case, 'shared64']
            data_d, data_b = data[audit[name]['roles']['directional']], data[audit[name]['roles']['shared64']]
            for j, (label, suffix, is_cached) in enumerate((
                ('New hit', 'new_hits', True), ('Lost hit', 'lost_hits', True),
                ('New false alarm', 'new_false_positives', False),
                ('Removed false alarm', 'fixed_false_positives', False),
            )):
                ax = axes[i, j]
                ax.set_axis_off()
                ids = data[f'{case}__matched__shared64__{suffix}']
                if not len(ids):
                    ax.set_title(f'{MODEL[name]} | {label}\nNone')
                    continue
                index = int(ids[0])
                source = 1 if is_cached else 0
                if is_cached:
                    pixels = np.load(cache / name / case / 'adv_images.npy', mmap_mode='r')[index, 0].copy()
                else:
                    with Image.open(base / paths[index]) as photo:
                        pixels = np.asarray(photo.convert('L')).copy() / 255
                ax.imshow(pixels, cmap='gray', vmin=0, vmax=1)
                pred = classes[data['predictions'][source, index]]
                az = data['test_azimuth'][index]
                ax.set_title(f'{MODEL[name]} | {label}\n#{index}  {classes[data["labels"][index]]} → {pred}   {az:.0f}°',
                             fontsize=8.5)
                ax.text(.5, -.03, f"Directional {data_d[source,index]:.2f} / {float(row_d['matched_threshold']):.2f}\n"
                        f"Shared {data_b[source,index]:.2f} / {float(row_b['matched_threshold']):.2f}",
                        ha='center', va='top', transform=ax.transAxes, fontsize=8)
    fig.suptitle('PGD 4/255  |  Directional vs shared pair at 5% false alarms', fontsize=14)
    fig.text(.5, .025, 'First evaluation ID per group. Numbers show score / decision threshold.', ha='center', fontsize=9)
    fig.subplots_adjust(top=.89, bottom=.11, hspace=.75, wspace=.28)
    fig.savefig(out / 'paired_examples.png', dpi=180, facecolor='white')
    plt.close(fig)


def report(out, metrics_lookup, paired, angles, audit, split, cfg):
    sizes = {k: len(v) for k, v in split.items()}
    lines = [
        '# MSTAR v3 浅层参考权重检验', '',
        f"同一批 2,425 张 MSTAR v3 原图和 12 组已有缓存。开发 {sizes['development']} 张，"
        f"正常阈值校准 {sizes['calibration']} 张，评价 {sizes['evaluation']} 张。按 ParentScene 互斥。"
        '旧评价集曾用于其他机制探索，当前结果定位为同数据探索复评。', '',
        '两层各保留 32 维，使用每类 32 张公共参考图。浅层先独立求权重，然后计算在深层用这套权重相对深层最优解增加的代价。'
        '组合分数为深层自身代价与增加项的对数稳健标准化值的加权和。'
        '方向法、单层和共享双层各自在开发集固定一套层配置，正常校准集只用于阈值。', '',
        '## 开发集选择', '',
        '| 模型 | 方向法（层 / 加权系数） | 最强单层（64 维） | 最强共享双层（64 维） |',
        '|---|---|---|---|',
    ]
    for model in MODELS:
        role = audit[model]['roles']
        lines.append(f"| {MODEL[model]} | {role['directional']} | {role['single64']} | {role['shared64']} |")
    lines += ['', '## 同误报数：检出率及配对增减', '',
              '经验 ROC 上每个方法以同样的误报数比较。分母为原图判对、缓存图判错的样本。'
              '加减为方向方法相比同预算最强共享双层的新增和丢失检出。', '',
              '| 模型 | 条件 | 错判数 | 单层 64 | 共享 64 | 方向法 | 方向法 AUROC（共享 64） | 新增 / 丢失 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    best = {(r['model'], r['condition']): r for r in paired
            if r['threshold_type'] == 'matched' and r['baseline'] == 'shared64'}
    for model in MODELS:
        for case in CASES:
            single, shared, directional = [metrics_lookup[model, case, role] for role in ('single64', 'shared64', 'directional')]
            n = int(directional['n_success'])
            p = best[model, case]
            hit = ' | '.join(f"{int(r['matched_hit'])/n:.1%}" for r in (single,shared,directional))
            lines.append(f"| {MODEL[model]} | {CONDITION[case]} | {n} | {hit} | "
                         f"{float(directional['auroc']):.4f} ({float(shared['auroc']):.4f}) | {p['gained']} / {p['lost']} |")
    lines += ['', '![逐条件检出率差异](paired_detection.png)', '',
              '## 机制与误报对照', '',
              '增减按每组 TPR 匹配方向法判断，均值给四个条件和三个模型同等权重，是描述统计。'
              '区间计数来自各组内部的 ParentScene 配对重采样。', '',
              '| 对照 | 同误报 胜 / 平 / 负 | 平均增量（百分点） | 区间全为正 / 全为负 | 冻结阈值 胜 / 平 / 负 |',
              '|---|---:|---:|---:|---:|']
    for name in (*PRIMARY_BASELINES, *MECHANISM):
        a, b, c, avg, pos, neg = summarize_pairs(paired, 'matched', name)
        f = summarize_pairs(paired, 'frozen', name)
        lines.append(f"| {LABEL[name]} | {a} / {b} / {c} | {avg:+.2f} | {pos} / {neg} | {f[0]} / {f[1]} / {f[2]} |")
    lines += ['', '冻结阈值取自独立正常校准集，一套阈值评价四组条件。'
              '按目标方位分六段，并按待测方位与预测类参考库最近方位的差距分段。'
              '方位只作为结果诊断，未用于选择或计算检测分数。', '',
              '| 模型 | 冻结阈值正常误报方向法 / 共享 64 | 按目标方位分段，方向法 / 共享 64（误报数/图数） |',
              '|---|---:|---|']
    for model in MODELS:
        pairs = []
        d, b = [metrics_lookup[model, CASES[0], role] for role in ('directional','shared64')]
        for start in range(0, 360, cfg['azimuth_bin_degrees']):
            a0, b0 = [next(r for r in angles if (r['model'], r['role'], r['threshold_type'], r['attribute'],
                    int(r['lo']),r['cohort']) == (model, role, 'frozen', 'target_az', start, 'all'))
                    for role in ('directional', 'shared64')]
            pairs.append(f"{start}°: {a0['fp']}/{b0['fp']}（共 {a0['n']} 张）")
        lines.append(f"| {MODEL[model]} | {d['frozen_fp']} / {b['frozen_fp']} | " + '，'.join(pairs) + ' |')
    lines += ['', '![命中与误报实例](paired_examples.png)', '',
              '- [逐条件 AUROC、冻结阈值和检出](metrics.csv)',
              '- [新增检出、丢失检出、误报变化和场景区间](paired.csv)',
              '- [正常方位和参考方位差分组](azimuth.csv)',
              '- [开发集全部候选的选择记录](development_selection.csv)',
              '- [独立复算](independent_check.json)', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    out = parser.parse_args().run.resolve()
    cfg = yaml.safe_load((out / 'config.yaml').read_text(encoding='utf-8'))
    paired, angles = [rows(out / f'{name}.csv') for name in ('paired','azimuth')]
    audit = read(out / 'verification.json')
    split, lookup = verify(out, rows(out / 'metrics.csv'), paired, angles, audit, cfg)
    report(out, lookup, paired, angles, audit, split, cfg)
    plot(out, paired)
    examples(out, cfg, lookup, audit)
    print((out / 'independent_check.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
