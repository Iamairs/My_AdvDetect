"""Equal-size follow-up using the original fitted features, samples and scene split."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import transform
from research.r018_aspect_reference.reporting import auc, interval, nrate, ratio_text, roc_threshold
from research.r018_aspect_reference.scoring import OfflineSimplex, circular_distance
from research.r018_aspect_reference.study import features, load_cache_groups, load_json, write_csv


MAIN = ['A_global64', 'C_angle64', 'E_feature64']
COMPARED_16 = ['B_global16', 'C_angle16', 'E_feature16']


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def scores_group(query, predictions, old, fit, fit_rows, shuffled_angles, old_refs, cfg, solver):
    angles = np.array([float(r['angle']) for r in fit_rows])
    labels = np.array([int(r['label']) for r in fit_rows])
    scenes = np.array([r['parent_scene'] for r in fit_rows])
    k = cfg['reference_count']
    count_16 = old_refs['C_angle16'].shape[1]
    names = ['C_angle64', 'E_feature64'] + [f'D64_shuffle{i:02d}' for i in range(len(shuffled_angles))]
    choices = {key: np.empty((len(old), k), dtype=np.int32) for key in names}
    out = []
    tolerance = cfg['solver']['max_gap']
    verification = {'baseline64_replay': 0, 'nearest16_replay': 0, 'largest_baseline_difference': 0.0}

    def objective(ids, q):
        return solver.score(fit[ids].transpose(1, 0, 2), q, cfg['eta'])[0]

    for i, (q, pred, record) in enumerate(zip(query, predictions, old, strict=True)):
        if pred != int(record['pred']):
            raise ValueError(f'Prediction differs from parent run: {record["path"]}')
        pool = np.flatnonzero((labels == pred) & (scenes != record['scene']))
        if len(pool) < k:
            raise ValueError(f'Insufficient 64-way coverage: {record["path"]}')
        angle = float(record['angle'])
        by_angle = pool[np.argsort(circular_distance(angles[pool], angle), kind='stable')[:k]]
        by_feature = pool[np.argsort(np.square(fit[pool] - q).mean(axis=(1, 2)), kind='stable')[:k]]
        permuted_pool = np.argsort(circular_distance(shuffled_angles[:, pool], angle), axis=1, kind='stable')[:, :k]
        by_shuffle = pool[permuted_pool]
        if not np.array_equal(by_angle[:count_16], old_refs['C_angle16'][i]):
            raise ValueError('Near-angle 16 is not the prefix of near-angle 64')
        if set(by_feature[:count_16]) != set(old_refs['E_feature16'][i]):
            raise ValueError('Feature-nearest 16 differs from parent run')
        for j, used in enumerate(by_shuffle):
            if not np.array_equal(used[:count_16], old_refs[f'D_shuffle{j:02d}'][i]):
                raise ValueError('The previous angle permutation was not preserved')

        row = {key: record[key] for key in ['case', 'test_id', 'path', 'scene', 'label', 'pred', 'angle', *MAIN[:1], *COMPARED_16]}
        row['near_max_angle_16'] = record['near_max_angle']
        row['near_max_angle_64'] = float(circular_distance(angles[by_angle], angle).max())
        for name, used in zip(names, [by_angle, by_feature, *by_shuffle], strict=True):
            choices[name][i] = used
            row[name] = objective(used, q)
            lower_dim_name = name.replace('D64_', 'D_').replace('64', '16')
            if row[name] > float(record[lower_dim_name]) + 2 * tolerance:
                raise ValueError(f'Increasing the reference set raised its optimum: {record["path"]}, {name}')
        if i < cfg['reference_replays_per_group']:
            for name in ['A_global64', 'C_angle16', 'E_feature16']:
                replayed = objective(old_refs[name][i], q)
                error = abs(replayed - float(record[name]))
                if error > 2 * tolerance:
                    raise ValueError(f'Parent score replay failed: {record["path"]}, {name}, {error}')
                verification['largest_baseline_difference'] = max(verification['largest_baseline_difference'], error)
                verification['baseline64_replay' if name == 'A_global64' else 'nearest16_replay'] += 1
        out.append(row)
        if (i + 1) % 400 == 0:
            print(f'{record["case"]}: {i + 1}/{len(old)}', flush=True)
    return out, choices, verification


def summarize(out, data, split, case_types, cfg):
    def normals(which, subset, name):
        return np.asarray([float(data[f'{which}_clean'][i][name]) for i in split[which][subset]])

    originals = [data['test_clean'][i] for i in split['cache_ids']]
    truth = np.array([r['label'] for r in originals])
    clean_correct = np.array([r['pred'] for r in originals]) == truth
    fpr = cfg['target_fpr']
    table, methods = [], {}
    shuffle = [key for key in data['test_clean'][0] if key.startswith('D64_')]
    for method in MAIN + COMPARED_16 + shuffle:
        v = normals('test', 'evaluation', method)
        t17 = calibrate_threshold(normals('val', 'calibration', method), fpr)['threshold']
        t15 = calibrate_threshold(normals('test', 'calibration', method), fpr)['threshold']
        tp = roc_threshold(v, fpr)
        info = {'t17': t17, 't15': t15, 'test_rocp_fpr': nrate(v > tp), 'test_rocp_threshold': tp,
                'test_fpr': nrate(v > t15), 'transfer_fpr': nrate(v > t17), 'cases': {}}
        for name, kind in case_types.items():
            z = np.array([float(r[method]) for r in data[name]])
            wrong = np.array([r['pred'] for r in data[name]]) != truth
            picked = clean_correct & wrong
            row = {'method': method, 'case': name, 'kind': kind, 'normal_fpr': info['test_fpr']['rate'],
                   'frozen_reject_all': nrate(z > t15), 'frozen_wrong_accepted': nrate(z <= t15, picked),
                   'roc5_tpr': nrate(z > tp, picked) if kind == 'perturbed' else None,
                   'auroc_success': auc(v, z[picked]) if kind == 'perturbed' else None}
            info['cases'][name] = row
            table.append({**row, **{'frozen_reject_all': row['frozen_reject_all']['count'],
                                     'frozen_wrong_accepted': row['frozen_wrong_accepted']['count'],
                                     'wrong_count': int(picked.sum()),
                                     'roc5_tpr': row['roc5_tpr']['rate'] if row['roc5_tpr'] else None}})
        methods[method] = info
    write_csv(out / 'case_metrics.csv', table)
    span = {}
    for suffix in [16, 64]:
        s = [float(data['test_clean'][i][f'near_max_angle_{suffix}']) for i in split['test']['evaluation']]
        span[suffix] = np.percentile(s, [50, 90, 100]).tolist()
    contrasts, null_results = {}, {}
    for case in cfg['primary_cases']:
        rows = data[case]
        successful = clean_correct & (np.array([r['pred'] for r in rows]) != truth)
        scenes = np.array([r['scene'] for r in rows])[successful]
        votes = {}
        for method in MAIN:
            z = np.array([float(r[method]) for r in rows])[successful]
            votes[method] = z > methods[method]['test_rocp_threshold']
        contrasts[case] = {method: interval(votes['C_angle64'], votes[method], scenes, cfg, 702) for method in ['A_global64', 'E_feature64']}
        null = [methods[x]['cases'][case]['roc5_tpr']['count'] for x in shuffle]
        got = int(votes['C_angle64'].sum())
        null_results[case] = {'n': int(successful.sum()), 'range': [min(null), float(np.median(null)), max(null)],
                              'equal_or_above': sum(n >= got for n in null), 'total': len(null)}
    result = {'scope': 'equal-size reference comparison on the two previously audited fixed caches',
              'normal_calibration15': len(split['test']['calibration']), 'normal_evaluation15': len(split['test']['evaluation']),
              'normal_calibration17': len(split['val']['calibration']), 'cache_clean_correct': int(clean_correct.sum()),
              'near_max_angle_quantiles': span, 'methods': methods, 'angle_shuffle64': null_results,
              'paired_difference_at_equal_fpr': contrasts}
    save_json(out / 'summary.json', result)
    lines = ['# MSTAR CSRD 同为 64 张参考的比较', '', '所有版本共用原分类器、PCA、正常校准与评价划分，以及同一组缓存样本。全局 64 沿用已复核分数。新跑近方位 64、特征近邻 64 和 19 组方位打乱 64。',
             '', '下表的检出数取评价 ROC 约 5% 正常误报率处，正常校准阈值冻结后的实际指标见 CSV。', '',
             '| 参考策略 | 17° 阈值迁移至 15° 误报 | 15° 重新校准误报 | ' + ' | '.join(cfg['primary_cases']) + ' |',
             '|---|---:|---:|' + '---:|' * len(cfg['primary_cases'])]
    label = {'A_global64': '全局 64（原版）', 'C_angle64': '近方位 64', 'E_feature64': '特征近邻 64',
             'B_global16': '全局 16', 'C_angle16': '近方位 16', 'E_feature16': '特征近邻 16'}
    for method in MAIN + COMPARED_16:
        d = methods[method]
        columns = [label[method], ratio_text(d['transfer_fpr']), ratio_text(d['test_fpr'])]
        columns.extend(ratio_text(d['cases'][name]['roc5_tpr']) for name in cfg['primary_cases'])
        lines.append('| ' + ' | '.join(columns) + ' |')
    lines += ['', '## 配对对照', '']
    for name, detail in null_results.items():
        lo, median, hi = detail['range']
        lines.append(f"- {name} 的 19 组打乱方位 64 参考中，检出数为 {lo}–{hi}/{detail['n']}，中位数 {median:g} 张。达到或超过真实方位方案的有 {detail['equal_or_above']}/{detail['total']} 组。")
    lines += ['', f"近方位 16 最远参考角差的中位数为 {span[16][0]:.1f}°，近方位 64 为 {span[64][0]:.1f}°。参考数量与角度范围的变化都计入观测结果。",
              '', '[逐条件指标](case_metrics.csv) · [完整汇总](summary.json) · [复核](verification.json)']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(out, settings):
    start = time.perf_counter()
    parent = resolve_path(settings['parent_run'])
    if load_json(parent / 'metadata.json')['status'] != 'complete' or load_json(parent / 'independent_verification.json')['status'] != 'passed':
        raise ValueError('Parent run is incomplete or not verified')
    cfg = {**load_config(parent / 'config.yaml'), **settings}
    torch.set_num_threads(cfg['cpu_threads'])
    binding = load_json(parent / 'input_binding.json')
    device = choose_device(binding['device'])
    dataset_root, checkpoint = map(resolve_path, (cfg['dataset_root'], cfg['checkpoint']))
    if (sha256_file(checkpoint), sha256_file(dataset_root / 'conversion_manifest.json')) != (binding['weight_sha256'], binding['conversion_manifest_sha256']):
        raise ValueError('Parent dataset and model no longer match')
    split = load_json(parent / 'split_manifest.json')
    save_json(out / 'split_manifest.json', split)
    save_json(out / 'input_binding.json', binding)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_classifier_dataset(payload, dataset_root)
    model = MstarResNet18(payload).to(device).eval()
    datasets = {key: MstarImages(dataset_root / key) for key in ['val', 'test']}
    manifest = load_json(dataset_root / 'conversion_manifest.json')
    by_path = {r['output']: r for r in manifest['records']}
    test_meta = [by_path[Path(path).relative_to(dataset_root).as_posix()] for path, _ in datasets['test'].dataset.samples]
    cases, audits, ids = load_cache_groups(cfg, test_meta, datasets['test'], binding['weight_sha256'], binding['conversion_manifest_sha256'])
    if ids != split['cache_ids'] or audits != binding['cache_files']:
        raise ValueError('Cache provenance no longer matches parent run')
    source_hashes = {}
    for name in ['config.yaml', 'input_binding.json', 'split_manifest.json', 'fit_reference_pool.csv', 'fit_state.pt', 'numeric_audit.json', 'independent_verification.json']:
        source_hashes[name] = sha256_file(parent / name)
    fit_state = torch.load(parent / 'fit_state.pt', weights_only=True, map_location='cpu')
    fit_rows = read_rows(parent / 'fit_reference_pool.csv')
    fit = fit_state['features'].numpy()
    shuffled = fit_state['angles_permuted'].numpy()
    params = fit_state['transforms']
    solver = OfflineSimplex(cfg['solver'])
    collected, checks = {}, {}
    expected_size = {f'{key}_clean': len(ds) for key, ds in datasets.items()}
    expected_size.update({key: len(ids) for key in cases})
    with threadpool_limits(limits=cfg['cpu_threads']):
        for group, n in expected_size.items():
            file, npz = f'{group}_scores.csv', f'{group}_references.npz'
            source_hashes.update({file: sha256_file(parent / file), npz: sha256_file(parent / npz)})
            old = read_rows(parent / file)
            if group.endswith('_clean'):
                ds = datasets[group.split('_')[0]]
                batches = DataLoader(ds, batch_size=cfg['batch_size'])
                for row, (path, label) in zip(old, ds.dataset.samples, strict=True):
                    png = Path(path)
                    if row['path'] != png.relative_to(dataset_root).as_posix() or int(row['label']) != label:
                        raise ValueError('Normal image identity differs from the previous run')
                    if sha256_file(png) != by_path[row['path']]['png_sha256']:
                        raise ValueError(f'Changed PNG: {png}')
            else:
                batches = cases[group]['images'].split(cfg['batch_size'])
                if [int(row['test_id']) for row in old] != ids:
                    raise ValueError('Cache order differs from the previous run')
            feat, pred = features(model, batches, cfg, device)
            q = np.stack([transform(x, t).numpy() for x, t in zip(feat, params)], axis=1).astype(np.float64)
            with np.load(parent / npz) as membership:
                old_refs = {key: membership[key] for key in ['A_global64', 'C_angle16', 'E_feature16', *[f'D_shuffle{i:02d}' for i in range(len(shuffled))]]}
            rows, selected, checks[group] = scores_group(q, pred, old, fit, fit_rows, shuffled, old_refs, cfg, solver)
            if len(rows) != n:
                raise ValueError('Score count does not match input count')
            collected[group] = rows
            write_csv(out / f'{group}_scores.csv', rows)
            np.savez_compressed(out / f'{group}_references.npz', **selected)
            print(f'{group}: complete ({len(rows)})', flush=True)
    for key, digest in source_hashes.items():
        if sha256_file(parent / key) != digest:
            raise ValueError(f'Parent asset changed during replay: {key}')
    summarize(out, collected, split, {name: case['kind'] for name, case in cases.items()}, cfg)
    save_json(out / 'verification.json', {'status': 'passed', 'parent_files_sha256': source_hashes,
              'groups': checks, 'dataset_and_cache_hashes_verified': True, 'nested_reference_checks': sum(expected_size.values()) * (len(shuffled) + 2),
              'qp_count': solver.solved, 'maximum_frank_wolfe_gap': solver.worst_gap, 'elapsed_seconds': time.perf_counter() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_v3_matched64.yaml')
    settings = load_config(parser.parse_args().config)
    if settings['reference_count'] != 64:
        raise ValueError('This run compares all selection rules at 64 references')
    out = create_run(settings, 'mstar-aspect-matched64')
    print(f'RUN_DIR={out}', flush=True)
    try:
        run(out, settings)
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')
    print(f'COMPLETE={out}', flush=True)


if __name__ == '__main__':
    main()
