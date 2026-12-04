"""Measure clean-to-perturbed activation distances using frozen MSTAR caches."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from layer_evidence import CASES, MODELS, ROOT, bootstrap, read, table


LAYERS = ('stem', 'stage1', 'stage2', 'stage3', 'stage4', 'head', 'logits', 'probabilities')
METRICS = ('l2', 'rms', 'relative_l2')
ENDPOINTS = (('stage1', 'stage4'), ('stem', 'head'), ('stem', 'logits'), ('stem', 'probabilities'))


def shifts(before, after):
    before, after = before.flatten(1), after.flatten(1)
    l2 = torch.linalg.vector_norm(after - before, dim=1)
    total = torch.linalg.vector_norm(before, dim=1) + torch.linalg.vector_norm(after, dim=1)
    return torch.stack((l2, l2 / before.shape[1]**.5, l2 / total.clamp_min(1e-12)), dim=1)


@torch.inference_mode()
def measure_case(view, stem, clean, cached_images, cfg, device):
    gen = np.random.default_rng(cfg['seed'])
    predictions, full, pooled, noise_checks = [], [], [], []
    start = 0
    for images, _, _ in DataLoader(clean, batch_size=cfg['batch_size']):
        stop = start + len(images)
        cached = torch.from_numpy(np.array(cached_images[start:stop], copy=True))
        original_delta = cached - images
        flip = torch.from_numpy(gen.random(tuple(images.shape), dtype=np.float32) < .5)
        opposite = images - original_delta
        can_flip = (opposite >= 0) & (opposite <= 1)
        control = torch.where(flip & can_flip, opposite, cached)
        noise_checks.append(torch.stack((
            ((control - images).abs() - original_delta.abs()).abs().flatten(1).amax(1),
            ((flip & can_flip & (original_delta != 0)).flatten(1).sum(1)
             / (original_delta != 0).flatten(1).sum(1).clamp_min(1)),
        ), dim=1).numpy())
        logits, maps = view.capture(torch.cat((images, cached, control)).to(device),
                                     [stem, *view.stages], head=True)
        predictions.append(logits.argmax(1).reshape(3, -1).T.cpu().numpy())
        values = [maps[stem], *[maps[name] for name in view.stages], maps['head'],
                  logits, logits.softmax(1)]
        batch_full, batch_pooled = [], []
        for i, value in enumerate(values):
            orig, altered, random = value.float().chunk(3)
            batch_full.append(torch.stack((shifts(orig, altered), shifts(orig, random)), dim=1))
            if 1 <= i <= 4:
                a, b, c = [view.stage_map(part).mean((2, 3)) for part in (orig, altered, random)]
                batch_pooled.append(torch.stack((shifts(a, b), shifts(a, c)), dim=1))
        full.append(torch.stack(batch_full, dim=2).cpu().numpy())
        pooled.append(torch.stack(batch_pooled, dim=2).cpu().numpy())
        start = stop
    return tuple(np.concatenate(parts) for parts in (predictions, full, pooled, noise_checks))


def summarize(model, case, predictions, full, pooled, labels, scenes, cfg):
    clean, adv, _ = predictions.T
    cohorts = {
        'all': np.ones(len(clean), dtype=bool),
        'clean_correct': clean == labels,
        'successful': (clean == labels) & (adv != labels),
        'still_correct': (clean == labels) & (adv == labels),
    }
    stage_rows, pair_rows = [], []
    for cohort, mask in cohorts.items():
        if not mask.any():
            continue
        for representation, values, layers in (
            ('full', full, LAYERS), ('pooled', pooled, LAYERS[1:5]),
        ):
            values = values[mask]
            for metric_idx, metric in enumerate(METRICS):
                for input_idx, input_type in enumerate(('cached', 'sign_random')):
                    matrix = values[:, input_idx, :, metric_idx].astype(np.float64)
                    keys = dict(model=model, condition=case, cohort=cohort, representation=representation,
                                metric=metric, input_type=input_type, n=len(matrix))
                    for j, layer in enumerate(layers):
                        col = matrix[:, j]
                        stage_rows.append(dict(**keys, layer=layer, mean=col.mean(), median=np.median(col),
                                               p25=np.quantile(col, .25), p75=np.quantile(col, .75)))
                    for start, end in ENDPOINTS:
                        if start not in layers or end not in layers:
                            continue
                        first, last = matrix[:, layers.index(start)], matrix[:, layers.index(end)]
                        positive = first > 1e-12
                        log_ratio = np.log(np.maximum(last[positive], 1e-12) / first[positive])
                        low, high = bootstrap(log_ratio, scenes[mask][positive], cfg['bootstrap_repeats'],
                                              cfg['seed']) if positive.any() else (np.nan, np.nan)
                        ordered = np.diff(matrix[:, layers.index(start):layers.index(end)+1], axis=1)
                        pair_rows.append(dict(**keys, start=start, end=end, ratio_n=int(positive.sum()),
                                              pct_greater=(last > first).mean(), strict_rise=(ordered > 0).all(1).mean(),
                                              median_ratio=np.median(last[positive] / first[positive]) if positive.any() else '',
                                              geometric_ratio=np.exp(log_ratio.mean()) if positive.any() else '',
                                              ratio_low=np.exp(low), ratio_high=np.exp(high)))
    return stage_rows, pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_feature_shift.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    cfg = {**yaml.safe_load((ROOT / cfg['base_config']).read_text(encoding='utf-8')), **cfg}
    snapshot = ROOT / cfg['source_snapshot']
    code = subprocess.check_output(['git', '-C', str(snapshot), 'rev-parse', 'HEAD'], text=True).strip()
    if code != cfg['source_commit']:
        raise ValueError('Project snapshot differs from configuration')
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r015_sar_benchmark.comparison import FeatureView

    out = create_run({**cfg, 'output_root': str(ROOT / cfg['output_root'])}, 'mstar-feature-shift')
    print(f'RUN_DIR={out}', flush=True)
    try:
        prior = ROOT / cfg['prior_run']
        prior_audit = read(prior / 'verification.json')
        base, cache, weights = (ROOT / cfg[name] for name in ('dataset', 'cache', 'weights'))
        manifest = base / 'conversion_manifest.json'
        inputs = read(cache / 'inputs.json')
        if not sha256_file(manifest) == prior_audit['data_sha256'] == inputs['conversion_manifest_sha256']:
            raise ValueError('Data manifest differs')
        if read(cache / 'verification.json')['status'] != 'passed':
            raise ValueError('Cache verification is missing')
        dataset = MstarImages(base / 'test')
        records = {row['output']: row for row in read(manifest)['records']}
        labels, scenes = [], []
        for i, ((path, label), cached) in enumerate(zip(dataset.dataset.samples, inputs['samples'], strict=True)):
            path = Path(path)
            relative = path.relative_to(base).as_posix()
            record = records[relative]
            if (i, relative, label, sha256_file(path)) != (
                cached['id'], cached['path'], cached['label'], cached['png_sha256']
            ) or dataset.classes[label] != record['class']:
                raise ValueError(f'Input ID or identity differs: {i}')
            labels.append(label)
            scenes.append(record['parent_scene'])
        labels, scenes = np.asarray(labels), np.asarray(scenes)
        eval_ids = np.asarray(read(prior / 'split.json')['evaluation'])
        summaries, endpoints, joint, audit = [], [], [], []
        torch.set_num_threads(4)
        device = torch.device(cfg['device'])
        feature_config = yaml.safe_load((snapshot / 'configs/experiments/studies/sar_benchmark/'
                                        'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))
        for model in MODELS:
            prior_model = prior_audit['models'][model]
            first = read(cache / model / CASES[0] / 'manifest.json')
            checkpoint = weights / Path(first['checkpoint']).name
            weight_digest = sha256_file(checkpoint)
            if not weight_digest == prior_model['checkpoint_sha256'] == inputs['checkpoint_sha256'][model]:
                raise ValueError(f'Checkpoint differs: {model}')
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            validate_classifier_dataset(payload, base)
            view = FeatureView(MstarClassifier(payload).to(device).eval(), feature_config['features'][model])
            with np.load(prior / f'{model}_evidence.npz', allow_pickle=False) as prior_model_data:
                for case in CASES:
                    parent = cache / model / case
                    images_path = parent / 'adv_images.npy'
                    if sha256_file(images_path) != prior_model['cached_cases'][case]['images_sha256']:
                        raise ValueError(f'Cache image bytes differ: {model}/{case}')
                    images = np.load(images_path, mmap_mode='r', allow_pickle=False)
                    if images.shape != (len(labels), 1, 128, 128) or images.dtype != np.float32:
                        raise ValueError(f'Unexpected cached shape: {model}/{case}')
                    pred, full, pooled, control = measure_case(view, cfg['stems'][model], dataset, images, cfg, device)
                    if control[:, 0].max() > 1e-6 or not np.isfinite(full).all() or not np.isfinite(pooled).all():
                        raise ValueError(f'Invalid measure or random control: {model}/{case}')
                    mismatch = (pred[:, :2] != np.column_stack((
                        prior_model_data['test__prediction'], prior_model_data[f'{case}__prediction'],
                    ))).sum(axis=0)
                    if mismatch.max() > 0:
                        raise ValueError(f'Differences in frozen predictions: {model}/{case}/{mismatch}')
                    stage_rows, pair_rows = summarize(model, case, pred[eval_ids], full[eval_ids],
                                                       pooled[eval_ids], labels[eval_ids], scenes[eval_ids], cfg)
                    summaries.extend(stage_rows)
                    endpoints.extend(pair_rows)
                    key = f'pca_l2_log_ratio95__{case}'
                    prior_ids, wrong_distance = prior_model_data[f'{key}__ids'], prior_model_data[f'{key}__ranks']
                    paired_ids = eval_ids[(pred[eval_ids, 0] == labels[eval_ids]) & (pred[eval_ids, 1] != labels[eval_ids])]
                    if not np.array_equal(prior_ids, paired_ids):
                        raise ValueError(f'Paired cohorts differ: {model}/{case}')
                    shift = full[prior_ids, 0, :, METRICS.index('relative_l2')]
                    shift_rises = shift[:, LAYERS.index('stage4')] > shift[:, LAYERS.index('stage1')]
                    wrong_farther = wrong_distance[:, 3] > wrong_distance[:, 0]
                    joint.append(dict(model=model, condition=case, n=len(prior_ids),
                                      larger_shift=int(shift_rises.sum()), farther_wrong_class=int(wrong_farther.sum()),
                                      both=int((shift_rises & wrong_farther).sum())))
                    audit.append(dict(model=model, condition=case, n=len(labels), evaluation_n=len(eval_ids),
                                      control_max_magnitude_error=float(control[:, 0].max()),
                                      control_mean_flipped_fraction=float(control[:, 1].mean()),
                                      clean_mismatches=int(mismatch[0]), cached_mismatches=int(mismatch[1]),
                                      control_accuracy=float((pred[eval_ids, 2] == labels[eval_ids]).mean())))
                    np.savez_compressed(out / f'{model}_{case}.npz', ids=np.arange(len(labels)), labels=labels,
                                        predictions=pred, full=full, pooled=pooled, noise_checks=control,
                                        layers=LAYERS, metrics=METRICS)
                    table(out / 'stage_summary.csv', summaries)
                    table(out / 'endpoint_summary.csv', endpoints)
                    table(out / 'joint_with_wrong_class.csv', joint)
                    save_json(out / 'verification.json', audit)
                    print(f'{model}/{case}: done', flush=True)
            del view
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')


if __name__ == '__main__':
    main()
