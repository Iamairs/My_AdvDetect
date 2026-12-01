from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.artifacts import save_json


PRIMARY = ['A_global64', 'B_global16', 'C_angle16', 'E_feature16', 'C_independent', 'C_last_layer']


def col(rows, key):
    return np.asarray([r[key] for r in rows])


def auc(normal, cases):
    if not len(cases):
        return None
    return float(roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(cases))], np.r_[normal, cases]))


def nrate(flags, mask=None):
    flags = flags if mask is None else flags[mask]
    return {'n': len(flags), 'count': int(flags.sum()), 'rate': float(flags.mean()) if len(flags) else None}


def ratio_text(q):
    return f"{q['count']}/{q['n']} ({q['rate']:.1%})" if q['rate'] is not None else '—'


def roc_threshold(normal, fpr):
    """Empirical ROC point, for description on evaluation negatives only."""
    return float(np.sort(normal)[len(normal) - 1 - int(np.floor(fpr * len(normal)))])


def interval(a, b, scenes, cfg, seed_offset):
    if not len(a):
        return None
    _, groups = np.unique(scenes, return_inverse=True)
    m = int(groups.max()) + 1
    counts = np.bincount(groups)
    diffs = np.bincount(groups, weights=np.asarray(a, float) - np.asarray(b, float))
    draws = np.random.default_rng(cfg['seed'] + seed_offset).integers(m, size=(cfg['bootstrap_repeats'], m))
    effects = diffs[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {'delta': float(np.mean(np.asarray(a, float) - np.asarray(b, float))),
            'low': float(np.quantile(effects, .025)), 'high': float(np.quantile(effects, .975)),
            'n_scenes': m, 'ci_scope': 'descriptive paired scene bootstrap; fixed thresholds'}


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(out, cfg, scores, partitions, cases, ids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    normal = [scores['test_clean'][i] for i in partitions['test']['evaluation']]
    original = [scores['test_clean'][i] for i in ids]
    cp = col(original, 'pred') == col(original, 'label')
    fig, axes = plt.subplots(1, len(cfg['primary_cases']), figsize=(12, 3.7), squeeze=False)
    for ax, name in zip(axes[0], cfg['primary_cases']):
        picked = cp & (col(scores[name], 'pred') != col(original, 'label'))
        for key, label in zip(PRIMARY[:4], ['Global 64', 'Global 16', 'Angle 16', 'Feature 16']):
            clean, adv = col(normal, key), col(scores[name], key)[picked]
            fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(clean)), np.ones(len(adv))], np.r_[clean, adv])
            ax.step(fpr, tpr, where='post', label=label, lw=1.6)
        ax.axvline(cfg['target_fpr'], color='0.4', ls=':', lw=1)
        ax.set(title=name, xlim=(0, .2), ylim=(0, 1.02), xlabel='Clean FPR')
        ax.grid(alpha=.15)
    axes[0, 0].set_ylabel('TPR on successful cached perturbations')
    axes[0, -1].legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'low_fpr_roc.png', dpi=200, facecolor='white')
    plt.close(fig)


def summarize(cfg, out, scores, partitions, cases, ids, audit):
    fpr = cfg['target_fpr']
    lookup = lambda split, subset: [scores[f'{split}_clean'][i] for i in partitions[split][subset]]
    val_cal, test_cal = lookup('val', 'calibration'), lookup('test', 'calibration')
    val_eval, test_eval = lookup('val', 'evaluation'), lookup('test', 'evaluation')
    cache_clean = [scores['test_clean'][i] for i in ids]
    truth = col(cache_clean, 'label')
    cp = col(cache_clean, 'pred') == truth
    normals_correct = col(test_eval, 'pred') == col(test_eval, 'label')
    methods = [key for key in test_eval[0] if key.startswith(('A_', 'B_', 'C_', 'D_', 'E_'))]
    angle_null = [x for x in methods if x.startswith('D_')]
    identity_null = [x for x in methods if x.startswith('C_identity')]
    summary = {'scope': 'fixed classifier-targeted caches and clean controls; exploratory; true aspect metadata',
               'splits': {k: {z: len(v) for z, v in s.items()} for k, s in partitions.items()},
               'cached_images': len(ids), 'cached_clean_correct': int(cp.sum()),
               'methods': {}, 'case_types': cases, 'numeric_audit': audit}
    case_csv, class_csv = [], []
    for key in methods:
        vc, tc = calibrate_threshold(col(val_cal, key), fpr), calibrate_threshold(col(test_cal, key), fpr)
        ve, te = col(val_eval, key), col(test_eval, key)
        threshold = tc['threshold']
        roc_cut = roc_threshold(te, fpr)
        info = {'calibration17': vc, 'calibration15': tc, 'val17_fpr': nrate(ve > vc['threshold']),
                'transfer17to15_fpr': nrate(te > vc['threshold']), 'test15_fpr': nrate(te > threshold),
                'test15_fpr_clean_correct': nrate(te > threshold, normals_correct),
                'test15_reject_natural_errors': nrate(te > threshold, ~normals_correct),
                'test15_q50': float(np.median(te)), 'test15_q95': float(np.quantile(te, .95)),
                'test_roc_fpr': float((te > roc_cut).mean()), 'case_metrics': {}}
        for name, kind in cases.items():
            z = col(scores[name], key)
            wrong = col(scores[name], 'pred') != truth
            successful = cp & wrong
            record = {'normal_source': 'all clean 15-degree evaluation images',
                      'case_reject': nrate(z > threshold), 'case_reject_original_correct': nrate(z > threshold, cp),
                      'wrong_after_correct': int(successful.sum()), 'reject_wrong_after_correct': nrate(z > threshold, successful),
                      'wrong_accepted_given_success': nrate(z <= threshold, successful),
                      'wrong_accepted_given_original_correct': nrate(wrong & (z <= threshold), cp)}
            if kind == 'perturbed':
                record.update(auroc_all=auc(te, z), auroc_success=auc(te, z[successful]),
                              auroc_paired_protocol=auc(col(cache_clean, key)[cp], z[successful]),
                              tpr_at_empirical_test_roc_fpr=nrate(z > roc_cut, successful))
            info['case_metrics'][name] = record
            case_csv.append({'case': name, 'kind': kind, 'method': key, 'clean_fpr': info['test15_fpr']['rate'],
                             'normal15_n': len(te), 'normal15_rejected': info['test15_fpr']['count'],
                             'case_n': len(z), 'case_rejected': record['case_reject']['count'], 'wrong_after_correct': int(successful.sum()),
                             'wrong_accepted_n': record['wrong_accepted_given_success']['count'],
                             'wrong_accepted_rate': record['wrong_accepted_given_success']['rate'],
                             'auroc_all': record.get('auroc_all'), 'auroc_success': record.get('auroc_success'),
                             'roc_tpr_at_5fpr': record.get('tpr_at_empirical_test_roc_fpr', {}).get('rate')})
        for label in sorted(set(col(test_eval, 'label'))):
            at_class = col(test_eval, 'label') == label
            actual = nrate(te > threshold, at_class)
            class_csv.append({'class_index': int(label), 'method': key, 'n': actual['n'], 'rejected': actual['count'],
                              'fpr': actual['rate'], 'median_score': float(np.median(te[at_class]))})
        summary['methods'][key] = info
    normal = {key: col(test_eval, key) for key in methods}
    model_metrics = summary['methods']
    thresholds = {key: v['calibration15']['threshold'] for key, v in model_metrics.items()}
    ckey = 'C_angle16'
    contrasts = {}
    for ref in ['A_global64', 'B_global16', 'E_feature16', 'C_independent']:
        a, b = normal[ckey] > thresholds[ckey], normal[ref] > thresholds[ref]
        row = {'test15_fpr_difference': interval(a, b, col(test_eval, 'scene'), cfg, 501),
               'now_accepted_normal': int((b & ~a).sum()), 'newly_rejected_normal': int((a & ~b).sum()),
               'cases': {}}
        for name in cfg['primary_cases']:
            z = scores[name]
            success = cp & (col(z, 'pred') != truth)
            ac = col(z, ckey)[success] <= thresholds[ckey]
            ab = col(z, ref)[success] <= thresholds[ref]
            row['cases'][name] = {'acceptance_difference': interval(ac, ab, col(z, 'scene')[success], cfg, 502),
                                  'newly_rejected_wrong': int((ab & ~ac).sum()), 'newly_accepted_wrong': int((ac & ~ab).sum())}
        contrasts[ref] = row
    summary['contrasts_C_minus_comparator'] = contrasts
    val = [r for r in scores['val_clean'] if r['label'] == r['pred']]
    near, far = col(val, ckey), col(val, 'diagnostic_far90')
    summary['normal_mechanism'] = {'val_clean_correct_n': len(val), 'near_beats_far_n': int((near < far).sum()),
                                  'near_median': float(np.median(near)), 'far90_median': float(np.median(far)),
                                  'paired_far_minus_near_median': float(np.median(far - near)),
                                  'test_predicted_class_far_reference_angle_q50_q90_max':
                                      np.percentile(col(test_eval, 'near_max_angle'), [50, 90, 100]).tolist()}

    def compare_null(keys):
        values = {}
        for name in cfg['primary_cases']:
            observed = model_metrics[ckey]['case_metrics'][name]['tpr_at_empirical_test_roc_fpr']['rate']
            null = np.array([model_metrics[key]['case_metrics'][name]['tpr_at_empirical_test_roc_fpr']['rate'] for key in keys])
            values[name] = {'actual': observed, 'null_min_median_max': np.percentile(null, [0, 50, 100]).tolist(),
                            'null_at_least_as_high': int((null >= observed).sum()), 'null_repeats': len(null)}
        return values

    summary['angle_shuffle_control'] = compare_null(angle_null)
    summary['identity_shuffle_control'] = compare_null(identity_null)
    save_csv(out / 'case_metrics.csv', case_csv)
    save_csv(out / 'clean_by_class.csv', class_csv)
    make_figures(out, cfg, scores, partitions, cases, ids)
    save_json(out / 'summary.json', summary)
    write_report(cfg, out, summary)


def write_report(cfg, out, s):
    m = s['methods']
    names = {'A_global64': 'A 全局64', 'B_global16': 'B 全局16', 'C_angle16': 'C 真实方位16',
             'E_feature16': 'E 特征近邻16', 'C_independent': 'C 逐层独立', 'C_last_layer': 'C 仅末层'}
    near = s['normal_mechanism']
    lines = ['# MSTAR v3 方位条件参照实验', '',
             '复用同一批已缓存样本的开发诊断。输入方位来自 Phoenix 标注。分类器保持固定，以下比较使用各方法独立的正常校准。', '',
             f"17° 校准/评价 {s['splits']['val']['calibration']}/{s['splits']['val']['evaluation']} 张，15° 校准/评价 {s['splits']['test']['calibration']}/{s['splits']['test']['evaluation']} 张。"
             f"缓存 {s['cached_images']} 张原图，正常正确 {s['cached_clean_correct']} 张。整个缓存采集场景与两个评价划分中的 15° 校准集互斥。", '',
             f"17° 正常正确图中，近方位分数低于约 90° 参考的计数为 {near['near_beats_far_n']}/{near['val_clean_correct_n']}，两组分数中位数为 "
             f"{near['near_median']:.4f} / {near['far90_median']:.4f}。15° 评价的第16个参考方位差 P50/P90/最大值为 "
             f"{' / '.join(f'{x:.1f}°' for x in near['test_predicted_class_far_reference_angle_q50_q90_max'])}。", '',
             '| 方法 | 17° 独立评价误报 | 17°→15° 误报 | 15° 重新校准后误报 |', '|---|---:|---:|---:|']
    for key in PRIMARY + [x for x in m if x.startswith('C_error')]:
        d = m[key]
        lines.append(f"| {names.get(key, key)} | {ratio_text(d['val17_fpr'])} | {ratio_text(d['transfer17to15_fpr'])} | {ratio_text(d['test15_fpr'])} |")
    for case in cfg['primary_cases']:
        lines += ['', f'## {case}', '', '| 方法 | 冻结阈值下错判放行 | 成功样本 AUROC | 评价 ROC 的 5% FPR 检出率 |', '|---|---:|---:|---:|']
        for key in PRIMARY + [x for x in m if x.startswith('C_error')]:
            d = m[key]['case_metrics'][case]
            lines.append(f"| {names.get(key, key)} | {ratio_text(d['wrong_accepted_given_success'])} | {d['auroc_success']:.4f} | {ratio_text(d['tpr_at_empirical_test_roc_fpr'])} |")
        null = s['angle_shuffle_control'][case]
        lo, med, hi = null['null_min_median_max']
        lines += ['', f"D 方位置换在 5% FPR 的检出率最小/中位/最大为 {lo:.1%}/{med:.1%}/{hi:.1%}。"
                  f"真实方位为 {null['actual']:.1%}，{null['null_at_least_as_high']}/{null['null_repeats']} 组置换达到或超过 C。"]
    lines += ['', '## 正常重采样对照', '', '| 对照 | A 全局64报警 | B 全局16报警 | C 真实方位16报警 | E 特征近邻16报警 |', '|---|---:|---:|---:|---:|']
    for case, kind in s['case_types'].items():
        if kind == 'normal_control':
            values = [ratio_text(m[key]['case_metrics'][case]['case_reject']) for key in PRIMARY[:4]]
            lines.append(f"| {case} | {' | '.join(values)} |")
    lines += ['', '5% FPR 的 ROC 读数是评价集上的描述性比较，冻结阈值的放行/误报计数来自独立正常校准。每个扰动分开计数，多个缓存复用同一批原图。',
              '当前 SOC 每类同一实体，缓存此前用于探索。结论覆盖标注方位这一离线设置。方位误差列使用同一个标准正态扰动抽样按指定标准差缩放，阈值各自重新校准。',
              '', f"数值审计覆盖 {s['numeric_audit']['qp_count']} 个解，最大 Frank–Wolfe gap 为 {s['numeric_audit']['max_frank_wolfe_gap']:.3g}。", '',
              '[完整汇总](summary.json) · [所有条件](case_metrics.csv) · [逐类误报](clean_by_class.csv) · [划分](split_manifest.json) · [审计](numeric_audit.json)',
              '', '![低误报区间 ROC](low_fpr_roc.png)', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
