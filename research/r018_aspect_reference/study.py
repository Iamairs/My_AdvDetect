from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn.functional import adaptive_avg_pool2d
from torch.utils.data import DataLoader

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.datasets.phoenix import read_header
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r018_aspect_reference.reporting import summarize
from research.r018_aspect_reference.scoring import ReferenceStudy, circular_distance


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def manifest_metadata(dataset_root, manifest, splits):
    indexed = {r['output']: r for r in manifest['records']}
    raw_root = Path(manifest['raw_root'])
    metadata = {}
    for split, images in splits.items():
        rows = []
        for i, (file, label) in enumerate(images.dataset.samples):
            path = Path(file)
            r = indexed[path.relative_to(dataset_root).as_posix()]
            source = raw_root / r['source']
            if sha256_file(source) != r['source_sha256'] or sha256_file(path) != r['png_sha256']:
                raise ValueError(f'Source/image hash mismatch: {path}')
            header, *_ = read_header(source)
            angle = float(header['TargetAz'])
            if not np.isfinite(angle) or header.get('ParentScene') != r['parent_scene']:
                raise ValueError(f'Missing or inconsistent acquisition metadata: {path}')
            rows.append(dict(r, id=i, label=label, angle=angle % 360))
        metadata[split] = rows
        print(f'Input identity verified: {split} {len(rows)}', flush=True)
    return metadata


def load_cache_groups(cfg, metadata, dataset, model_hash, manifest_hash):
    groups, audits, reference = {}, {}, None
    for definition in cfg['caches']:
        root = resolve_path(definition['root'])
        binding = load_json(root / 'binding.json')
        audit = root / 'independent_verification.json'
        if load_json(audit)['status'] != 'passed' or load_json(root / 'final_validation.json')['status'] != 'passed':
            raise ValueError(f'Cache has not been verified: {root}')
        if (binding['model_sha256'], binding['conversion_manifest_sha256']) != (model_hash, manifest_hash):
            raise ValueError(f'Wrong model or data version: {root}')
        # Existing local, independently audited outputs include NumPy scalar metadata.
        clean = torch.load(root / 'clean.pt', map_location='cpu', weights_only=True)
        ids = list(map(int, clean['ids']))
        if len(set(ids)) != len(ids) or ids != [r['id'] for r in binding['entries']]:
            raise ValueError('Cache IDs differ from the binding or are not unique')
        for local, i in enumerate(ids):
            r, bound = metadata[i], binding['entries'][local]
            original, label, _ = dataset[i]
            if (bound['path'], bound['png_sha256'], bound['label']) != (r['output'], r['png_sha256'], label):
                raise ValueError('Cache image identity failed')
            if not torch.equal(original, clean['images'][local]) or label != int(clean['labels'][local]):
                raise ValueError('Cached clean pixels or labels failed')
        if clean['binding_sha256'] != binding['binding_sha256'] or (reference is not None and ids != reference):
            raise ValueError('Caches do not share a single paired sample set')
        reference = ids
        audit_files = ['binding.json', 'clean.pt', 'independent_verification.json', 'final_validation.json']
        for names, kind in [('perturbations', 'perturbed'), ('normal_controls', 'normal_control')]:
            for name in definition[names]:
                file = root / f'{name}.pt'
                payload = torch.load(file, map_location='cpu', weights_only=False)
                if (payload['binding_sha256'] != binding['binding_sha256'] or list(map(int, payload['ids'])) != ids
                        or not torch.equal(payload['labels'], clean['labels'])):
                    raise ValueError(f'Invalid case binding: {name}')
                x = payload['images']
                if x.shape != clean['images'].shape or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
                    raise ValueError(f'Invalid images or scale: {name}')
                groups[name] = {'images': x, 'kind': kind, 'ids': ids, 'stored': payload['per_sample']}
                audit_files.append(file.name)
        audits[definition['root']] = {name: sha256_file(root / name) for name in audit_files}
    return groups, audits, reference


def split_scenes(rows, fraction, seed, exempt_ids=()):
    banned = {rows[i]['parent_scene'] for i in exempt_ids}
    pool = sorted({r['parent_scene'] for r in rows} - banned)
    count = max(1, round(fraction * len(pool)))
    chosen = set(np.random.default_rng(seed).choice(pool, size=count, replace=False).tolist())
    masks = np.asarray([r['parent_scene'] in chosen for r in rows])
    cal, evaluation = np.flatnonzero(masks), np.flatnonzero(~masks)
    if set(cal) & set(exempt_ids) or len(cal) == 0 or len(evaluation) == 0:
        raise ValueError('Invalid scene split')
    if {rows[i]['label'] for i in cal} != {r['label'] for r in rows}:
        raise ValueError('Score-blind normal calibration omitted an entire class')
    return {'calibration': cal.tolist(), 'evaluation': evaluation.tolist(),
            'calibration_scenes': sorted(chosen), 'excluded_cache_scenes': sorted(banned)}


@torch.inference_mode()
def features(model, batches, cfg, device):
    pooled = [[] for _ in cfg['stages']]
    logits = []
    for batch in batches:
        x = batch if isinstance(batch, torch.Tensor) else batch[0]
        pred, maps = model.forward_with_stages(x.to(device))
        logits.append(pred.cpu())
        for storage, stage in zip(pooled, cfg['stages']):
            storage.append(adaptive_avg_pool2d(maps[stage - 1], 1).flatten(1).cpu())
    return [torch.cat(x) for x in pooled], torch.cat(logits).argmax(dim=1).numpy()


def score_group(study, group, z, predictions, records, angle_errors):
    scores, selections = [], []
    spans = []
    for i, (q, pred, r, error) in enumerate(zip(z, predictions, records, angle_errors)):
        value, used = study.score(q, int(pred), r['angle'], r['parent_scene'], error, group == 'val_clean')
        ids = used['C_angle16']
        spans.append(float(circular_distance(study.angles[ids], r['angle']).max()))
        scores.append({'case': group, 'test_id': r['id'], 'path': r['output'], 'scene': r['parent_scene'],
                       'serial': r['target_serial'], 'label': r['label'], 'pred': int(pred), 'angle': r['angle'],
                       'angle_error_draw': float(error), 'near_max_angle': spans[-1], **value})
        selections.append(used)
        if (i + 1) % 400 == 0:
            print(f'  {group} scored {i + 1}/{len(z)}', flush=True)
    print(f'{group}: {len(scores)} scored', flush=True)
    return scores, {name: np.stack([row[name] for row in selections]) for name in selections[0]}


def run(cfg, out):
    started = time.perf_counter()
    torch.set_num_threads(cfg['cpu_threads'])
    device = choose_device(cfg['device'])
    dataset_root, checkpoint = map(resolve_path, (cfg['dataset_root'], cfg['checkpoint']))
    manifest_path = dataset_root / 'conversion_manifest.json'
    manifest = load_json(manifest_path)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_classifier_dataset(payload, dataset_root)
    model = MstarResNet18(payload).to(device).eval()
    datasets = {k: MstarImages(dataset_root / k) for k in ['train', 'val', 'test']}
    if any(d.classes != model.classes for d in datasets.values()):
        raise ValueError('Class order mismatch')
    meta = manifest_metadata(dataset_root, manifest, datasets)
    model_hash, manifest_hash = sha256_file(checkpoint), sha256_file(manifest_path)
    cases, source_audits, ids = load_cache_groups(cfg, meta['test'], datasets['test'], model_hash, manifest_hash)
    partitions = {'val': split_scenes(meta['val'], cfg['validation_calibration_scene_fraction'], cfg['seed'] + 101),
                  'test': split_scenes(meta['test'], cfg['test_calibration_scene_fraction'], cfg['seed'] + 102, ids)}
    save_json(out / 'split_manifest.json', {**partitions, 'cache_ids': ids})
    save_json(out / 'input_binding.json', {'device': str(device), 'weight_sha256': model_hash,
                                          'conversion_manifest_sha256': manifest_hash, 'cache_files': source_audits,
                                          'source_and_png_files_verified': len(manifest['records'])})
    sources = [Path(__file__), Path(__file__).with_name('scoring.py'), Path(__file__).with_name('reporting.py')]
    (out / 'source_snapshot').mkdir()
    for source in sources:
        shutil.copyfile(source, out / 'source_snapshot' / source.name)
    write_csv(out / 'fit_reference_pool.csv', meta['train'])

    def read(split):
        return features(model, DataLoader(datasets[split], batch_size=cfg['batch_size']), cfg, device)

    def column(split, name):
        return np.asarray([row[name] for row in meta[split]])

    fit, _ = read('train')
    detector = ReferenceStudy(fit, column('train', 'label'), column('train', 'angle'), column('train', 'parent_scene'), cfg)
    torch.save({'transforms': detector.transforms, 'features': torch.from_numpy(detector.fit),
                'angles_permuted': torch.from_numpy(detector.angle_null),
                'identity_permutations': [torch.from_numpy(x) for x in detector.identity_permutations]}, out / 'fit_state.pt')
    all_scores, all_selection = {}, {}
    normal_predictions = {}
    angle_errors = {}
    for split, seed in [('val', 103), ('test', 104)]:
        group = f'{split}_clean'
        inputs, pred = read(split)
        normal_predictions[split] = pred
        angle_errors[split] = np.random.default_rng(cfg['seed'] + seed).standard_normal(len(pred))
        all_scores[group], all_selection[group] = score_group(detector, group, detector.embed(inputs), pred,
                                                             meta[split], angle_errors[split])
        write_csv(out / f'{group}_scores.csv', all_scores[group])
    for name, case in cases.items():
        inputs, pred = features(model, case['images'].split(cfg['batch_size']), cfg, device)
        for pos, entry in enumerate(case['stored']):
            if pred[pos] != entry['adversarial_prediction'] or normal_predictions['test'][ids[pos]] != entry['clean_prediction']:
                raise ValueError(f'Classifier replay mismatch on {name}, position {pos}')
        all_scores[name], all_selection[name] = score_group(detector, name, detector.embed(inputs), pred,
                                                            [meta['test'][i] for i in ids], angle_errors['test'][ids])
        write_csv(out / f'{name}_scores.csv', all_scores[name])
    for group, selection in all_selection.items():
        np.savez_compressed(out / f'{group}_references.npz', **selection)
    audit = {'status': 'passed', 'scores_groups': {k: len(v) for k, v in all_scores.items()},
             'qp_count': detector.solver.solved, 'max_frank_wolfe_gap': detector.solver.worst_gap,
             'raw_png_cache_identity_verified': True, 'predictions_replayed': len(cases) * len(ids),
             'elapsed_seconds': time.perf_counter() - started}
    save_json(out / 'numeric_audit.json', audit)
    summarize(cfg, out, all_scores, partitions, {name: case['kind'] for name, case in cases.items()}, ids, audit)


def main():
    parser = argparse.ArgumentParser(description='Offline aspect-conditioned CSRD evaluation on fixed MSTAR caches.')
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_v3.yaml')
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = create_run(cfg, 'mstar-aspect-reference')
    print(f'RUN_DIR={out}', flush=True)
    try:
        with threadpool_limits(limits=cfg['cpu_threads']):
            run(cfg, out)
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')
    print(f'COMPLETE={out}', flush=True)


if __name__ == '__main__':
    main()
