"""Dynamic reference retrieval from feature-distance and circular-aspect ranks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import transform
from research.r018_aspect_reference.matched_count import MAIN, read_rows
from research.r018_aspect_reference.reporting import auc, col, interval, nrate, roc_threshold
from research.r018_aspect_reference.scoring import OfflineSimplex, circular_distance
from research.r018_aspect_reference.study import features, load_cache_groups, load_json, write_csv


def select_references(feature_distance, angle_distances, count, angle_fraction):
    # Equal distances have equal ranks. Stable ordering breaks final ties by training ID.
    f = rankdata(feature_distance)
    a = rankdata(angle_distances, axis=1)
    cost = (1 - angle_fraction) * f + angle_fraction * a
    return np.argsort(cost, axis=1, kind='stable')[:, :count]


def evaluate(all_rows, splits, types, methods, cfg, out):
    clean = all_rows['test_clean']
    paired = [clean[i] for i in splits['cache_ids']]
    correct = col(paired, 'pred') == col(paired, 'label')
    thresholds, results = {}, {}
    ev = splits['test']['evaluation']
    for method in methods:
        scores = col(clean, method).astype(float)
        tau = calibrate_threshold(scores[splits['test']['calibration']], cfg['target_fpr'])['threshold']
        transfer_tau = calibrate_threshold(col(all_rows['val_clean'], method).astype(float)[splits['val']['calibration']], cfg['target_fpr'])['threshold']
        cutoff = roc_threshold(scores[ev], cfg['target_fpr'])
        thresholds[method] = dict(cal15=tau, cal17=transfer_tau, empirical=cutoff)
        result = {'clean15': nrate(scores[ev] > tau), 'transfer': nrate(scores[ev] > transfer_tau), 'cases': {}}
        for case, kind in types.items():
            rows = all_rows[case]
            z = col(rows, method).astype(float)
            success = correct & (col(rows, 'pred') != col(rows, 'label'))
            case_result = {'frozen_alarms_all': nrate(z > tau), 'frozen_wrong_alarms': nrate(z > tau, success)}
            if kind == 'perturbed':
                case_result.update(roc5=nrate(z > cutoff, success), auroc=auc(scores[ev], z[success]))
            result['cases'][case] = case_result
        results[method] = result
    nulls = [m for m in methods if m.startswith('shuffle')]
    diagnostics = {}
    for case in cfg['primary_cases']:
        rows = all_rows[case]
        success = correct & (col(rows, 'pred') != col(rows, 'label'))
        flags = {m: col(rows, m).astype(float)[success] > thresholds[m]['empirical'] for m in ['hybrid', 'E_feature64']}
        a, b = flags.values()
        null_counts = [results[m]['cases'][case]['roc5']['count'] for m in nulls]
        diagnostics[case] = dict(additional=int((a & ~b).sum()), lost=int((~a & b).sum()),
                                 change=interval(a, b, col(rows, 'scene')[success], cfg, 903),
                                 shuffle_range=np.percentile(null_counts,[0,50,100]).tolist(),
                                 shuffles_ge=sum(c >= int(a.sum()) for c in null_counts))
    save_json(out/'summary.json', dict(thresholds=thresholds, methods=results, paired=diagnostics,
              reference_overlap_mean=float(np.mean([all_rows['test_clean'][i]['feature_overlap'] for i in ev]))))


def run(settings, out):
    parent = resolve_path(settings['baseline_run'])
    training = resolve_path(settings['fit_run'])
    cfg = {**load_config(training/'config.yaml'), **settings}
    for p in (training, parent):
        if load_json(p/'metadata.json')['status'] != 'complete':
            raise ValueError('Incomplete parent run')
    if load_json(parent/'independent_replay.json')['status'] != 'passed':
        raise ValueError('Baseline replay did not pass')
    binding = load_json(parent/'input_binding.json')
    splits = load_json(parent/'split_manifest.json')
    if splits != load_json(training/'split_manifest.json') or binding != load_json(training/'input_binding.json'):
        raise ValueError('Parent bindings or scene partitions disagree')
    verified = load_json(parent/'verification.json')['parent_files_sha256']
    for name in ('fit_state.pt','fit_reference_pool.csv'):
        if sha256_file(training/name) != verified[name]:
            raise ValueError('Fit asset changed: '+name)
    dsroot = resolve_path(cfg['dataset_root'])
    weights = resolve_path(cfg['checkpoint'])
    if sha256_file(weights) != binding['weight_sha256'] or sha256_file(dsroot/'conversion_manifest.json') != binding['conversion_manifest_sha256']:
        raise ValueError('Model/data binding changed')
    payload = torch.load(weights, weights_only=True, map_location='cpu')
    validate_classifier_dataset(payload, dsroot)
    device = choose_device(binding['device'])
    model = MstarResNet18(payload).to(device).eval()
    datasets = {k: MstarImages(dsroot/k) for k in ('val','test')}
    by_path = {r['output']: r for r in load_json(dsroot/'conversion_manifest.json')['records']}
    meta = [by_path[Path(p).relative_to(dsroot).as_posix()] for p,_ in datasets['test'].dataset.samples]
    cases, hashes, ids = load_cache_groups(cfg, meta, datasets['test'], binding['weight_sha256'], binding['conversion_manifest_sha256'])
    if hashes != binding['cache_files'] or ids != splits['cache_ids']:
        raise ValueError('Cache identity mismatch')
    fit = torch.load(training/'fit_state.pt', weights_only=True, map_location='cpu')
    refs = fit['features'].numpy()
    pool_rows = read_rows(training/'fit_reference_pool.csv')
    classes = col(pool_rows, 'label').astype(int)
    scenes = col(pool_rows,'parent_scene')
    null = fit['angles_permuted'].numpy()[:cfg['shuffled_controls']]
    angles = np.vstack([col(pool_rows,'angle').astype(float), null])
    variants = ['hybrid'] + [f'shuffle{i:02d}' for i in range(len(null))]
    solver = OfflineSimplex(cfg['solver'])
    all_rows = {}
    for group in ['val_clean','test_clean',*cases]:
        print(group, flush=True)
        previous = read_rows(parent/f'{group}_scores.csv')
        if group in cases:
            batches = cases[group]['images'].split(cfg['batch_size'])
            if [int(r['test_id']) for r in previous] != ids:
                raise ValueError('Unpaired cached inputs')
        else:
            ds = datasets[group.split('_')[0]]
            for r,(p,label) in zip(previous,ds.dataset.samples,strict=True):
                if int(r['label']) != label or r['path'] != Path(p).relative_to(dsroot).as_posix() or sha256_file(Path(p)) != by_path[r['path']]['png_sha256']:
                    raise ValueError('Clean image identity changed')
            batches = DataLoader(ds, batch_size=cfg['batch_size'])
        feat,predictions = features(model,batches,cfg,device)
        queries = np.stack([transform(x,t).numpy() for x,t in zip(feat,fit['transforms'])],axis=1).astype(float)
        rows, selections = [], []
        with np.load(parent/f'{group}_references.npz') as file:
            feature_baseline, angle_baseline = file['E_feature64'], file['C_angle64']
        for i,(q,pred,old) in enumerate(zip(queries,predictions,previous,strict=True)):
            if pred != int(old['pred']):
                raise ValueError('Prediction changed')
            pool = np.flatnonzero((classes == pred) & (scenes != old['scene']))
            fd = np.square(refs[pool]-q).mean(axis=(1,2))
            ad = circular_distance(angles[:,pool], float(old['angle']))
            k = cfg['reference_count']
            fid = pool[np.argsort(fd,kind='stable')[:k]]
            aid = pool[np.argsort(ad[0],kind='stable')[:k]]
            if not np.array_equal(fid,feature_baseline[i]) or not np.array_equal(aid,angle_baseline[i]):
                raise ValueError('Baseline retrieval differs')
            chosen = pool[select_references(fd,ad,k,cfg['angle_fraction'])]
            row = {name:old[name] for name in ['test_id','scene','path','label','pred',*MAIN]}
            row['feature_overlap'] = len(set(fid) & set(chosen[0]))
            for m,indices in zip(variants,chosen,strict=True):
                row[m] = solver.score(refs[indices].transpose(1,0,2),q,cfg['eta'])[0]
            rows.append(row)
            selections.append(chosen[0])
        write_csv(out/f'{group}_scores.csv',rows)
        np.save(out/f'{group}_hybrid_refs.npy',np.stack(selections))
        all_rows[group] = rows
    evaluate(all_rows,splits,{k:v['kind'] for k,v in cases.items()},[*MAIN,*variants],cfg,out)
    save_json(out/'verification.json',dict(qp_count=solver.solved, max_gap=solver.worst_gap,
              baseline_retrieval_pairs_checked=sum(map(len,all_rows.values())), fit_and_cache_hashes_verified=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_v3_hybrid.yaml')
    cfg = load_config(parser.parse_args().config)
    out = create_run(cfg,'mstar-hybrid')
    print(out,flush=True)
    try:
        torch.set_num_threads(4)
        with threadpool_limits(limits=4):
            run(cfg,out)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')
