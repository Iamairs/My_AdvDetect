"""Evaluate frozen prediction-routed CSRD scores and benign image controls."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.models.mstar import MstarClassifier
from evaluate_six_attacks import ScoreCapture, frozen_detector
from conditional_gap_audit import METHODS, read_csv, read_json, turnover
from ig_fusion import alarms, area, create_run, finish_run, load_config, resolve_path, same_fpr_rule, save_json, sha256_file, write_rows
from mechanism_audit import qp
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_online_gap_controls.yaml'
ARCHIVE = {'I': 'independent', 'G': 'constraint_gap', 'S': 'shared'}


def benign_images(images, operation, value, seed):
    if operation == 'gain':
        result = images * value
    elif operation == 'contrast':
        center = images.mean(dim=(-1, -2), keepdim=True)
        result = center + (images - center) * value
    elif operation == 'shift':
        pixels = int(value)
        result = F.pad(images, (pixels, 0, 0, 0), mode='reflect')[..., :images.shape[-1]]
    elif operation == 'speckle_proxy':
        noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(seed))
        result = images * torch.exp(value * noise - value**2 / 2)
    else:
        raise ValueError(f'Unknown benign operation: {operation}')
    return result.clamp(0, 1)


def score_points(references, points, prediction, frozen):
    joint = qp(references, points, prediction, frozen)[0]
    pieces = [qp(references[:, :, 32*k:32*(k+1)], points[:, 32*k:32*(k+1)], prediction, frozen)[0]
              for k in range(3)]
    independent = np.mean(pieces, axis=0)
    assert (joint-independent).min() >= -2*frozen['detector']['gap_limit']
    return dict(I=independent, G=np.maximum(joint-independent, 0), S=joint)


def pixel_rms(images, altered):
    return np.concatenate([np.sqrt(np.mean((np.asarray(altered[i:i+64])-images[i:i+64].numpy())**2, axis=(1, 2, 3)))
                           for i in range(0, len(images), 64)])


def evaluate_scores(model, source, oracle_rows, images, opts):
    audit = read_json(source / f'{model}_audit.json')['inputs']
    cache_root = resolve_path(audit['evaluation_cache'])
    with np.load(source / f'{model}_scores.npz', allow_pickle=False) as old:
        clean = {m: old[f'{key}_normal'] for m, key in ARCHIVE.items()}
        prediction, truth = old['normal_pred'], old['labels']
        boundaries = {m: same_fpr_rule(clean[m], opts['target_fpr']) for m in METHODS}
        for m in METHODS:
            assert alarms(clean[m], *boundaries[m][:2]).sum() == boundaries[m][2]
        attack_rows, conditions, retention, transfer = [], [], [], []
        for condition in opts['conditions']:
            library = cache_root / model / condition
            manifest = read_json(library / 'manifest.json')
            assert manifest['checkpoint_sha256'] == audit['checkpoint_sha256']
            assert sha256_file(library / 'scores.npz') == manifest['scores_sha256']
            with np.load(library / 'scores.npz', allow_pickle=False) as cached:
                np.testing.assert_array_equal(cached['labels'], truth)
                np.testing.assert_array_equal(cached['sample_ids'], np.arange(len(truth)))
                np.testing.assert_array_equal(cached['adv_predictions'], old[f'{condition}_pred'])
            pixels_path = library / 'adv_images.npy'
            assert sha256_file(pixels_path) == manifest['adv_sha256']
            pixels = np.load(pixels_path, mmap_mode='r', allow_pickle=False)
            rms = pixel_rms(images, pixels)
            del pixels
            ok = (prediction == truth) & (old[f'{condition}_pred'] != truth)
            np.testing.assert_array_equal(ok, old[f'{condition}_success'])
            ids = np.flatnonzero(ok)
            values = {m: old[f'{key}_{condition}'] for m, key in ARCHIVE.items()}
            hits = {m: alarms(values[m], *boundaries[m][:2]) for m in METHODS}
            for m in METHODS:
                threshold, fraction, budget, _ = boundaries[m]
                conditions.append(dict(model=model, condition=condition, method=m, n=len(ids),
                                       tpr=float(hits[m][ok].mean()), auroc=area(clean[m], values[m][ok]),
                                       threshold=threshold, tie_fraction=fraction, false_positive_budget=budget))
            subset = [r for r in oracle_rows if r['condition'] == condition]
            np.testing.assert_array_equal([int(r['id']) for r in subset], ids)
            oracle_rescued = np.array([r['group'] == 'rescued' for r in subset])
            delta = (hits['S'] - hits['I'])[ids]
            retention.append(dict(model=model, condition=condition, n=len(ids), oracle_rescued=int(oracle_rescued.sum()),
                                  still_rescued=int((oracle_rescued & (delta > 0)).sum()),
                                  still_detected_by_S=float(hits['S'][ids][oracle_rescued].sum()),
                                  online_new_rescues=int((~oracle_rescued & (delta > 0)).sum())))
            for j, idx in enumerate(ids):
                attack_rows.append(dict(model=model, condition=condition, id=int(idx), path=subset[j]['path'],
                                        oracle_group=subset[j]['group'], rms=float(rms[idx]),
                                        I_margin=float(values['I'][idx] - boundaries['I'][0]),
                                        **{m: float(values[m][idx]) for m in METHODS},
                                        **{f'{m}_hit': float(hits[m][idx]) for m in METHODS},
                                        **{f'delta_{m}': float(values[m][idx]-clean[m][idx]) for m in METHODS}))
        for m, key in ARCHIVE.items():
            cal17 = old[f'{key}_cal17']
            threshold, fraction, budget, _ = same_fpr_rule(cal17, opts['target_fpr'])
            transfer.append(dict(model=model, method=m, n17=len(cal17), n15=len(truth), fpr17=budget/len(cal17),
                                 fpr15=float(alarms(clean[m], threshold, fraction).mean()), threshold=threshold))
    return attack_rows, conditions, retention, transfer, clean, prediction


def evaluate_benign(model, opts, frozen, images, labels, classes, clean, prediction):
    source = resolve_path(opts['source_run'])
    base = resolve_path(frozen['baseline_runs'][model])
    checkpoint = resolve_path(frozen['checkpoint_dir']) / Path(load_config(base/'config.yaml')['checkpoints'][model]).name
    root = resolve_path(frozen['dataset_root'])
    audit = read_json(source / f'{model}_audit.json')
    assert sha256_file(checkpoint) == audit['inputs']['checkpoint_sha256']
    assert sha256_file(root/'conversion_manifest.json') == audit['inputs']['dataset_sha256']
    device = torch.device(opts['device'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    validate_classifier_dataset(payload, root)
    classifier = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    assert classifier.classes == classes
    feature_run = resolve_path(frozen['spaced_blocks']['feature_run'])
    spatial_run = resolve_path(frozen['spaced_blocks']['three_block_run'])
    info = load_config(spatial_run/'config.yaml')['information']
    layers = audit['layers']
    with (np.load(feature_run/f'{model}_features.npz', allow_pickle=False) as pooled,
          np.load(spatial_run/f'{model}_features.npz', allow_pickle=False) as grids):
        encode, _, _ = frozen_detector(frozen, info, layers, pooled, grids)
        references = encode([pooled[f'train__{layer}'] for layer in layers], grids[f'train__grid__{layers[0]}'])[pooled['refs']]
        np.testing.assert_array_equal(pooled['test_y'], labels)
    capture = ScoreCapture(classifier, layers, layers[:1], info, device)

    def capture_points(inputs):
        features, pred = capture.collect(inputs, opts['feature_batch_size'], False)
        return encode([features[f'gap__{layer}'] for layer in layers], features[f'grid__{layers[0]}']), pred

    original_points, replay_pred = capture_points(images)
    same = replay_pred == prediction
    assert int((~same).sum()) <= opts['max_clean_prediction_mismatch']
    original_scores = score_points(references, original_points, prediction, frozen)
    replay_errors = {}
    for m in METHODS:
        replay_errors[m] = float(np.max(np.abs(original_scores[m][same] - clean[m][same])))
        assert replay_errors[m] <= opts['clean_score_replay_tolerance'], (model, m, replay_errors[m])
    print(f'{model}: clean replay failures {int((~same).sum())}, errors {replay_errors}', flush=True)
    boundaries = {m: same_fpr_rule(clean[m], opts['target_fpr']) for m in METHODS}
    rows = []
    for label, (operation, value) in opts['benign'].items():
        altered = benign_images(images, operation, value, opts['seed'])
        rms = pixel_rms(images, altered)
        points, changed = capture_points(altered)
        del altered
        scores = score_points(references, points, changed, frozen)
        fixed = {m: v.copy() for m, v in scores.items()}
        switch = prediction != changed
        if switch.any():
            switched = score_points(references, points[switch], prediction[switch], frozen)
            for m in METHODS:
                fixed[m][switch] = switched[m]
        hits = {m: alarms(scores[m], *boundaries[m][:2]) for m in METHODS}
        for i in range(len(labels)):
            rows.append(dict(model=model, condition=label, id=i, rms=float(rms[i]), clean_prediction=int(prediction[i]),
                             changed_prediction=int(changed[i]), true_class=int(labels[i]),
                             prediction_switch=int(switch[i]), still_correct=int(same[i] and prediction[i] == changed[i] == labels[i]),
                             **{m: float(scores[m][i]) for m in METHODS},
                             **{f'{m}_hit': float(hits[m][i]) for m in METHODS},
                             **{f'delta_{m}': float(scores[m][i]-clean[m][i]) for m in METHODS},
                             **{f'fixed_delta_{m}': float(fixed[m][i]-clean[m][i]) for m in METHODS}))
        print(f'{model}: {label} done', flush=True)
    del classifier, payload, capture
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return rows, dict(model=model, checkpoint_sha256=audit['inputs']['checkpoint_sha256'],
                      normal_prediction_mismatch_ids=np.flatnonzero(~same).tolist(), normal_replay_errors=replay_errors)


def summarize(rows, benign=False):
    groups = {}
    for row in rows:
        for subset in ['all', *(['still_correct'] if benign and row['still_correct'] else [])]:
            groups.setdefault((row['model'], row['condition'], subset), []).append(row)
    tables = []
    for (model, condition, subset), selected in groups.items():
        get = lambda key: np.array([r[key] for r in selected])
        delta = get('S_hit') - get('I_hit')
        tables.append(dict(model=model, condition=condition, subset=subset, n=len(selected),
                           median_pixel_rms=float(np.median(get('rms'))), median_G=float(np.median(get('G'))),
                           G_p95=float(np.quantile(get('G'), .95)),
                           median_delta_I=float(np.median(get('delta_I'))), median_delta_G=float(np.median(get('delta_G'))),
                           median_fixed_delta_G=float(np.median(get('fixed_delta_G'))) if benign else '',
                           prediction_switch=float(get('prediction_switch').mean()) if benign else '',
                           I_alarm=float(get('I_hit').mean()), G_alarm=float(get('G_hit').mean()), S_alarm=float(get('S_hit').mean()),
                           S_only=float(np.maximum(delta, 0).sum()), I_only=float(np.maximum(-delta, 0).sum())))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    opts = load_config(parser.parse_args().config)
    output = create_run(opts, 'mstar-csrd-online-gap-controls')
    print(f'RUN_DIR={output}', flush=True)
    settings = opts['online_gap_controls']
    source = resolve_path(settings['source_run'])
    frozen = load_config(source/'config.yaml')
    oracle = resolve_path(settings['oracle_run'])
    assert read_json(oracle/'independent_verification.json')['status'] == 'passed'
    oracle_rows = read_csv(oracle/'attack_alarms.csv')
    columns = {key: [] for key in ('attack_alarms', 'operating_points', 'rescue_retention', 'angle_split_transfer', 'benign_alarms')}
    audit = []
    threads = frozen['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    try:
        _, classes, images, labels, identity = read_data(dict(dataset_root=frozen['dataset_root'], split='test'))
        with threadpool_limits(limits=threads):
            for model in settings['models']:
                split = read_json(resolve_path(frozen['baseline_runs'][model])/'split_manifest.json')
                assert identity == split['test']
                results = evaluate_scores(model, source, [r for r in oracle_rows if r['model'] == model], images, settings)
                for dest, rows in zip(list(columns.values())[:4], results[:4], strict=True):
                    dest.extend(rows)
                print(f'{model}: online attack scores compared', flush=True)
                controls, model_audit = evaluate_benign(model, settings, frozen, images, labels.numpy(), classes, *results[4:])
                columns['benign_alarms'].extend(controls)
                audit.append(model_audit)
                for key, rows in columns.items():
                    write_rows(output/f'{key}.csv', rows)
        for key, rows in [('attack_summary', summarize(columns['attack_alarms'])),
                          ('benign_summary', summarize(columns['benign_alarms'], benign=True)),
                          ('attack_turnover', turnover(columns['attack_alarms']))]:
            write_rows(output/f'{key}.csv', rows)
        save_json(output/'verification.json', dict(status='passed', models=audit, oracle_alarm_sha256=sha256_file(oracle/'attack_alarms.csv'),
                  counts={key: len(value) for key, value in columns.items()}))
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete')


if __name__ == '__main__':
    main()
