"""Score existing validation caches and the natural errors in the full clean evaluation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import choose_medoids, transform
from research.r018_aspect_reference.matched_count import MAIN, read_rows
from research.r018_aspect_reference.reporting import col, nrate, ratio_text
from research.r018_aspect_reference.scoring import OfflineSimplex, circular_distance
from research.r018_aspect_reference.study import features, load_json, write_csv


NAMES = dict(zip(MAIN, ['原版全局 64', '近方位 64', '特征近邻 64'], strict=True))


def load_validation_cache(root, case, dataset, split_rows, binding):
    stored = load_json(root / 'binding.json')
    audit = load_json(root / 'independent_verification.json')
    if audit['status'] != 'passed' or (stored['model_sha256'], stored['conversion_manifest_sha256']) != (
            binding['weight_sha256'], binding['conversion_manifest_sha256']):
        raise ValueError(f'Cache is not verified for this model and dataset: {root}')
    clean = torch.load(root / 'clean.pt', weights_only=True, map_location='cpu')
    changed = torch.load(root / f'{case}.pt', weights_only=False, map_location='cpu')  # Audited local cache.
    ids = [int(entry['id']) for entry in stored['entries']]
    if len(set(ids)) != len(ids) or ids != list(clean['ids']) or ids != list(changed['ids']):
        raise ValueError('Cache identities do not align')
    if any(p['binding_sha256'] != stored['binding_sha256'] for p in [clean, changed]):
        raise ValueError('Cached tensors do not match binding')
    if (not torch.equal(clean['labels'], changed['labels']) or changed['images'].shape != clean['images'].shape
            or not torch.isfinite(changed['images']).all() or changed['images'].min() < 0 or changed['images'].max() > 1):
        raise ValueError('Unexpected cache labels, image shape or image range')
    for j, i in enumerate(ids):
        entry, row = stored['entries'][j], split_rows[i]
        x, label, _ = dataset[i]
        if (entry['path'] != row['path'] or label != int(row['label']) or label != int(clean['labels'][j])
                or not torch.equal(x, clean['images'][j]) or int(clean['logits'][j].argmax()) != int(row['pred'])):
            raise ValueError(f'Original cache pixels, labels or predictions changed: {row["path"]}')
        if sha256_file(Path(dataset.dataset.samples[i][0])) != entry['png_sha256']:
            raise ValueError('Cached clean PNG differs from audited binding')
    hashes = {file: sha256_file(root / file) for file in ['clean.pt', f'{case}.pt', 'binding.json', 'independent_verification.json']}
    return ids, changed, hashes


def run(out, cfg):
    parent, fit_path = map(resolve_path, (cfg['parent_run'], cfg['fit_run']))
    if any(load_json(p / 'metadata.json')['status'] != 'complete' for p in [parent, fit_path]):
        raise ValueError('Previous study did not finish')
    binding = load_json(parent / 'input_binding.json')
    if binding != load_json(fit_path / 'input_binding.json'):
        raise ValueError('Parent runs have different identities')
    orig = load_config(fit_path / 'config.yaml')
    dataset_root, checkpoint = map(resolve_path, (orig['dataset_root'], orig['checkpoint']))
    if (sha256_file(checkpoint) != binding['weight_sha256']
            or sha256_file(dataset_root / 'conversion_manifest.json') != binding['conversion_manifest_sha256']):
        raise ValueError('Data or classifier has changed')
    torch.set_num_threads(orig['cpu_threads'])
    split = load_json(parent / 'split_manifest.json')
    summary = load_json(parent / 'summary.json')
    normal = read_rows(parent / 'test_clean_scores.csv')
    heldout = [normal[i] for i in split['test']['evaluation']]
    naturally_wrong = col(heldout, 'label') != col(heldout, 'pred')
    original_cached = set(split['cache_ids'])
    natural = {'n': len(heldout), 'wrong': int(naturally_wrong.sum()),
               'wrong_scenes': len(set(col(heldout, 'scene')[naturally_wrong])), 'methods': {}}
    for key in MAIN:
        rejected = col(heldout, key).astype(float) > summary['methods'][key]['t15']
        natural['methods'][key] = {'correct_image_alarm': nrate(rejected, ~naturally_wrong), 'natural_error_alarm': nrate(rejected, naturally_wrong)}

    validation = read_rows(parent / 'val_clean_scores.csv')
    dataset = MstarImages(dataset_root / 'val')
    caches = [load_validation_cache(resolve_path(c['root']), c['case'], dataset, validation, binding)
              for c in cfg['validation_caches']]
    all_ids = set().union(*(set(ids) for ids, _, _ in caches))
    excluded_scenes = {validation[i]['scene'] for i in all_ids}
    include_cal = [validation[i] for i in split['val']['calibration'] if validation[i]['scene'] not in excluded_scenes]
    include_eval = [validation[i] for i in split['val']['evaluation'] if validation[i]['scene'] not in excluded_scenes]
    taus = {key: calibrate_threshold(col(include_cal, key).astype(float), orig['target_fpr'])['threshold'] for key in MAIN}
    val_fpr = {key: nrate(col(include_eval, key).astype(float) > taus[key]) for key in MAIN}
    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    validate_classifier_dataset(payload, dataset_root)
    device = choose_device(binding['device'])
    model = MstarResNet18(payload).to(device).eval()
    f = torch.load(fit_path / 'fit_state.pt', weights_only=True, map_location='cpu')
    fit = f['features'].numpy()
    fit_rows = read_rows(fit_path / 'fit_reference_pool.csv')
    angles, labels, scenes = col(fit_rows, 'angle').astype(float), col(fit_rows, 'label').astype(int), col(fit_rows, 'parent_scene')
    fixed = {}
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        take = choose_medoids(torch.from_numpy(fit[ids].reshape(len(ids), -1)), 64, orig['seed'] + int(label)).numpy()
        fixed[label] = np.r_[ids[take], ids[~np.isin(np.arange(len(ids)), take)]]
    prior_val = np.load(fit_path / 'val_clean_references.npz')['A_global64']
    for i, row in enumerate(validation):
        bank = fixed[int(row['pred'])]
        if not np.array_equal(bank[scenes[bank] != row['scene']][:64], prior_val[i]):
            raise ValueError('Rebuilt global reference IDs disagree with parent')
    solver = OfflineSimplex(orig['solver'])
    validation_results = {}
    for config, (ids, changed, hashes) in zip(cfg['validation_caches'], caches, strict=True):
        z, prediction = features(model, changed['images'].split(orig['batch_size']), orig, device)
        query = np.stack([transform(layer, t).numpy() for layer, t in zip(z, f['transforms'])], axis=1).astype(np.float64)
        rows = []
        for i, q, pred, record in zip(ids, query, prediction, changed['per_sample'], strict=True):
            row = validation[i]
            if int(pred) != record['adversarial_prediction'] or int(row['pred']) != record['clean_prediction']:
                raise ValueError('Cached prediction replay disagrees')
            success = row['pred'] == row['label'] and int(pred) != int(row['label'])
            if success != record['attack_success']:
                raise ValueError('Cached correctness transition differs')
            pool = np.flatnonzero((labels == pred) & (scenes != row['scene']))
            global_ids = fixed[pred]
            refs = [global_ids[scenes[global_ids] != row['scene']][:64],
                    pool[np.argsort(circular_distance(angles[pool], float(row['angle'])), kind='stable')[:64]],
                    pool[np.argsort(np.square(fit[pool] - q).mean(axis=(1, 2)), kind='stable')[:64]]]
            score = {key: solver.score(fit[take].transpose(1, 0, 2), q, orig['eta'])[0] for key, take in zip(MAIN, refs, strict=True)}
            rows.append({'id': i, 'scene': row['scene'], 'path': row['path'], 'correct_to_wrong': success, **score})
        write_csv(out / f'{config["label"]}.csv', rows)
        wrong = col(rows, 'correct_to_wrong').astype(bool)
        validation_results[config['label']] = {'n': len(rows), 'wrong': int(wrong.sum()), 'cache_hashes': hashes,
                                                'alarm': {k: nrate(col(rows, k) > taus[k], wrong) for k in MAIN}}
    result = {'status': 'passed', 'natural_errors': natural, 'validation_caches': validation_results,
              'distinct_validation_images': len(all_ids), 'test_cache_images_already_scored': len(original_cached),
              'new_test_cache_images': 0, 'val_independent_calibration_n': len(include_cal),
              'val_independent_normal_eval_n': len(include_eval), 'val_thresholds': taus, 'val_normal_fpr': val_fpr,
              'max_qp_gap': solver.worst_gap, 'qp_count': solver.solved}
    save_json(out / 'summary.json', result)
    lines = ['# 既有缓存补查及正常错判诊断', '', '已核验 15° 缓存没有额外独立原图可并入原 61 张结果。', '',
             f'另对 {len(all_ids)} 张 17° 验证缓存做检测评分。两批分开保留，校准和正常误报评估排除两批缓存的全部场景。', '',
             '| 参考策略 | 17° 正常图误报 | 17° SMGAA3 缓存检出 | 17° 另一配置缓存检出 | 15° 自然错判报警 | 15° 自然正确报警 |',
             '|---|---:|---:|---:|---:|---:|']
    for k in MAIN:
        values = [val_fpr[k], *(case['alarm'][k] for case in validation_results.values()),
                  natural['methods'][k]['natural_error_alarm'], natural['methods'][k]['correct_image_alarm']]
        lines.append('| ' + ' | '.join([NAMES[k], *(ratio_text(value) for value in values)]) + ' |')
    lines += ['', '15° 自然错判是完全未加入扰动的图。它回答检测器是否会对分类器本来的错误报警，不用于估计 SMGAA3 检出率。',
              '', '[核查与结果](summary.json)']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_v3_cache_followup.yaml')
    settings = load_config(parser.parse_args().config)
    directory = create_run(settings, 'mstar-cache-followup')
    print(f'RUN_DIR={directory}', flush=True)
    try:
        with threadpool_limits(limits=4):
            run(directory, settings)
    except Exception as exc:
        finish_run(directory, 'failed', error=str(exc))
        raise
    finish_run(directory, 'complete')
