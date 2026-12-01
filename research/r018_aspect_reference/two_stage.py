"""Score feature shortlists reranked by circular aspect distance, using frozen inputs."""
from __future__ import annotations

import argparse
import sys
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
from research.r018_aspect_reference.matched_count import read_rows
from research.r018_aspect_reference.reporting import auc, col, interval, nrate, ratio_text, roc_threshold
from research.r018_aspect_reference.scoring import OfflineSimplex, circular_distance
from research.r018_aspect_reference.study import features, load_cache_groups, load_json, write_csv


BASELINE = 'E_feature64'


def summarize(groups, splits, counts, variants, cfg, out):
    clean = groups['test_clean']
    normal_cal, normal_eval = (splits['test'][x] for x in ('calibration', 'evaluation'))
    clean_pair = [clean[i] for i in splits['cache_ids']]
    pair_correct = col(clean_pair, 'pred') == col(clean_pair, 'label')
    results, paired = {}, {}
    for method in [BASELINE, *variants]:
        clean_scores = col(clean, method).astype(float)
        observed = clean_scores[normal_eval]
        tau = calibrate_threshold(clean_scores[normal_cal], cfg['target_fpr'])['threshold']
        roc_cutoff = roc_threshold(observed, cfg['target_fpr'])
        item = {'threshold': tau, 'roc_cutoff': roc_cutoff, 'clean_fpr': nrate(observed > tau), 'cases': {}}
        for name, rows in groups.items():
            if name.endswith('_clean'):
                continue
            successful = pair_correct & (col(rows, 'pred') != col(rows, 'label'))
            scores = col(rows, method).astype(float)
            item['cases'][name] = {'all_alarms': nrate(scores > tau),
                                   'wrong_alarms': nrate(scores > tau, successful),
                                   'roc5': nrate(scores > roc_cutoff, successful),
                                   'auroc': auc(observed, scores[successful])}
        results[method] = item
    for count in counts:
        method, other = f'angle{count}', f'feature{count}'
        nulls = [m for m in variants if m.startswith(f'shuffle{count}_')]
        rows_by_case = {}
        for case in cfg['primary_cases']:
            rows = groups[case]
            successful = pair_correct & (col(rows, 'pred') != col(rows, 'label'))
            a, b = [col(rows, m).astype(float)[successful] > results[m]['roc_cutoff'] for m in (method, other)]
            null_counts = [results[m]['cases'][case]['roc5']['count'] for m in nulls]
            rows_by_case[case] = {'gained': int((a & ~b).sum()), 'lost': int((~a & b).sum()),
                                  'interval': interval(a, b, col(rows, 'scene')[successful], cfg, 930),
                                  'shuffle_min_median_max': np.percentile(null_counts, [0, 50, 100]).tolist(),
                                  'shuffles_at_least_as_high': sum(n >= a.sum() for n in null_counts),
                                  'num_shuffles': len(null_counts)}
            rows_by_case[case]['shuffles_at_least_as_high'] = int(rows_by_case[case]['shuffles_at_least_as_high'])
        paired[count] = rows_by_case
    coverage = {key: float(np.median(col([clean[i] for i in normal_eval], key).astype(float)))
                for count in counts for key in (f'feature{count}_max_angle', f'angle{count}_max_angle', f'overlap{count}')}
    save_json(out/'summary.json', {'normal_calibration': len(normal_cal), 'normal_evaluation': len(normal_eval),
                                  'methods': results, 'paired': paired, 'median_reference_statistics': coverage})
    lines = ['# 先按特征取 64 张，再按方位筛参考图', '',
             f'各方法用 {len(normal_cal)} 张正常图独立校准，在 {len(normal_eval)} 张正常图上测实际误报。表内检出率取评价 ROC 约 5% 正常误报处。',
             '', '| 选法 | 冻结阈值误报 | ' + ' | '.join(cfg['primary_cases']) + ' |',
             '|---|---:|' + '---:|' * len(cfg['primary_cases'])]
    for method in [BASELINE, *(name for count in counts for name in (f'feature{count}', f'angle{count}'))]:
        item = results[method]
        label = (f'64 张特征候选中按方位取 {method[5:]}' if method.startswith('angle') else
                 '纯特征 64' if method == BASELINE else f'纯特征 {method[7:]}')
        values = [ratio_text(item['clean_fpr']), *[ratio_text(item['cases'][c]['roc5']) for c in cfg['primary_cases']]]
        lines.append('| ' + ' | '.join([label, *values]) + ' |')
    lines.extend(['', '样本来自原实验缓存，结果用于同批配对比较。', '',
                  '[阈值、AUROC 和逐图得失汇总](summary.json)'])
    (out/'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(settings, out):
    fit_run, baseline = map(resolve_path, (settings['fit_run'], settings['baseline_run']))
    cfg = {**load_config(fit_run/'config.yaml'), **settings}
    counts = cfg['reference_counts']
    k = cfg['candidate_count']
    if k != 64 or not counts or len(counts) != len(set(counts)) or any(not 0 < n < k for n in counts):
        raise ValueError('Each distinct reference count must be between 1 and 63')
    binding = load_json(baseline/'input_binding.json')
    splits = load_json(baseline/'split_manifest.json')
    if load_json(baseline/'metadata.json')['status'] != 'complete' or load_json(baseline/'independent_replay.json')['status'] != 'passed':
        raise ValueError('Incomplete baseline')
    if binding != load_json(fit_run/'input_binding.json') or splits != load_json(fit_run/'split_manifest.json'):
        raise ValueError('Baseline and fit run use different inputs')
    verified = load_json(baseline/'verification.json')['parent_files_sha256']
    for name in ('fit_state.pt', 'fit_reference_pool.csv'):
        if sha256_file(fit_run/name) != verified[name]:
            raise ValueError(f'Fit asset changed: {name}')
    dataset_root, checkpoint = map(resolve_path, (cfg['dataset_root'], cfg['checkpoint']))
    manifest_path = dataset_root/'conversion_manifest.json'
    if (sha256_file(checkpoint), sha256_file(manifest_path)) != (binding['weight_sha256'], binding['conversion_manifest_sha256']):
        raise ValueError('Model or image manifest no longer matches')
    device = choose_device(binding['device'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_classifier_dataset(payload, dataset_root)
    model = MstarResNet18(payload).to(device).eval()
    datasets = {key: MstarImages(dataset_root/key) for key in ('val', 'test')}
    manifest = {r['output']: r for r in load_json(manifest_path)['records']}
    test_meta = [manifest[Path(path).relative_to(dataset_root).as_posix()] for path, _ in datasets['test'].dataset.samples]
    cases, hashes, ids = load_cache_groups(cfg, test_meta, datasets['test'], binding['weight_sha256'], binding['conversion_manifest_sha256'])
    if hashes != binding['cache_files'] or ids != splits['cache_ids']:
        raise ValueError('Cached inputs no longer match')
    state = torch.load(fit_run/'fit_state.pt', map_location='cpu', weights_only=True)
    refs = state['features'].numpy()
    pool_rows = read_rows(fit_run/'fit_reference_pool.csv')
    classes, scenes = col(pool_rows, 'label').astype(int), col(pool_rows, 'parent_scene')
    n_null = cfg['shuffled_controls']
    null = state['angles_permuted'].numpy()[:n_null]
    if not n_null or len(null) != n_null:
        raise ValueError('Requested angle controls are unavailable')
    angles = np.vstack([col(pool_rows, 'angle').astype(float), null])
    variants = [name for n in counts for name in (f'feature{n}', f'angle{n}', *(f'shuffle{n}_{j:02d}' for j in range(n_null)))]
    out_rows, replay_error = {}, 0.0
    solver = OfflineSimplex(cfg['solver'])
    for group in ('test_clean', *cases):
        previous = read_rows(baseline/f'{group}_scores.csv')
        if group == 'test_clean':
            dataset = datasets['test']
            for row,(path,label) in zip(previous,dataset.dataset.samples,strict=True):
                image_path = Path(path)
                if row['path'] != image_path.relative_to(dataset_root).as_posix() or int(row['label']) != label or sha256_file(image_path) != manifest[row['path']]['png_sha256']:
                    raise ValueError('Clean identity differs from baseline')
            batches = DataLoader(dataset,batch_size=cfg['batch_size'])
        else:
            if [int(r['test_id']) for r in previous] != ids:
                raise ValueError('Cache identity order changed')
            batches = cases[group]['images'].split(cfg['batch_size'])
        feat, predictions = features(model,batches,cfg,device)
        queries = np.stack([transform(x,t).numpy() for x,t in zip(feat,state['transforms'])],axis=1).astype(float)
        with np.load(baseline/f'{group}_references.npz') as selected:
            previous_candidates = selected[BASELINE]
        rows, selections = [], []
        for i,(q,pred,old) in enumerate(zip(queries,predictions,previous,strict=True)):
            if pred != int(old['pred']):
                raise ValueError('Prediction differs from baseline')
            eligible = np.flatnonzero((classes == pred) & (scenes != old['scene']))
            distance = np.square(refs[eligible]-q).mean(axis=(1,2))
            candidates = eligible[np.argsort(distance,kind='stable')[:k]]
            if len(candidates) != k or not np.array_equal(candidates,previous_candidates[i]):
                raise ValueError('First stage must match the original feature 64 candidate set')
            aspect_distance = circular_distance(angles[:,candidates],float(old['angle']))
            ranked = np.argsort(aspect_distance,axis=1,kind='stable')
            row = {field:old[field] for field in ('test_id','path','scene','label','pred','angle',BASELINE)}
            picked = {}
            for n in counts:
                picked[f'feature{n}'] = candidates[:n]
                picked[f'angle{n}'] = candidates[ranked[0,:n]]
                for j in range(n_null):
                    picked[f'shuffle{n}_{j:02d}'] = candidates[ranked[j+1,:n]]
                row[f'feature{n}_max_angle'] = float(aspect_distance[0,:n].max())
                row[f'angle{n}_max_angle'] = float(aspect_distance[0,ranked[0,:n]].max())
                row[f'overlap{n}'] = int(np.intersect1d(picked[f'feature{n}'],picked[f'angle{n}']).size)
            for name, membership in picked.items():
                row[name] = solver.score(refs[membership].transpose(1,0,2),q,cfg['eta'])[0]
                # The 64-reference QP admits every subset by assigning other weights zero.
                if row[name]+2*cfg['solver']['max_gap'] < float(row[BASELINE]):
                    raise ValueError('Subset fit better than its parent candidate set')
            if i < 3:
                score = solver.score(refs[candidates].transpose(1,0,2),q,cfg['eta'])[0]
                replay_error = max(replay_error,abs(score-float(row[BASELINE])))
            rows.append(row)
            selections.append(np.concatenate([candidates, *(picked[f'angle{n}'] for n in counts)]))
            if (i+1)%600 == 0:
                print(f'{group}: {i+1}/{len(previous)}',flush=True)
        write_csv(out/f'{group}_scores.csv',rows)
        np.save(out/f'{group}_selected.npy',np.stack(selections))
        out_rows[group] = rows
        print(f'{group}: complete ({len(rows)})',flush=True)
    if replay_error > 2*cfg['solver']['max_gap']:
        raise ValueError('Baseline score replay differs')
    summarize(out_rows,splits,counts,variants,cfg,out)
    save_json(out/'verification.json', {'status':'passed','cache_and_fit_binding':True,'qp_count':solver.solved,
              'max_gap':solver.worst_gap,'validated_candidate_sets':sum(map(len,out_rows.values())),
              'baseline_replay_max_error':replay_error})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_v3_two_stage.yaml')
    settings = load_config(parser.parse_args().config)
    out = create_run(settings,'mstar-two-stage')
    print(f'RUN_DIR={out}',flush=True)
    try:
        torch.set_num_threads(4)
        with threadpool_limits(limits=4):
            run(settings,out)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')
