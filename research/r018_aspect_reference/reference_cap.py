"""Compare a larger CSRD reference set against the frozen 32- and 64-image sets."""
from __future__ import annotations

import argparse

from research.r018_aspect_reference import two_stage as base

np, torch = base.np, base.torch
METHODS = ('feature32', base.BASELINE, 'expanded')


def summarize(rows, splits, cfg):
    clean = rows['test_clean']
    calibration, evaluation = (splits['test'][part] for part in ('calibration', 'evaluation'))
    paired_correct = np.asarray([clean[i]['pred'] == clean[i]['label'] for i in splits['cache_ids']])
    success = {case: paired_correct & (base.col(rows[case], 'pred') != base.col(rows[case], 'label'))
               for case in cfg['primary_cases']}
    methods = {}
    for method in METHODS:
        scores = base.col(clean, method).astype(float)
        normal = scores[evaluation]
        tau = base.calibrate_threshold(scores[calibration], cfg['target_fpr'])['threshold']
        cutoff = base.roc_threshold(normal, cfg['target_fpr'])
        item = {'threshold': tau, 'roc_cutoff': cutoff, 'clean_fpr': base.nrate(normal > tau),
                'matched_fpr': base.nrate(normal > cutoff), 'cases': {}}
        for case, mask in success.items():
            case_scores = base.col(rows[case], method).astype(float)
            item['cases'][case] = {'auroc': base.auc(normal, case_scores[mask]),
                                   'all_auroc': base.auc(normal, case_scores),
                                   'roc5': base.nrate(case_scores > cutoff, mask),
                                   'frozen_tpr': base.nrate(case_scores > tau, mask)}
        methods[method] = item
    paired = {}
    for case, mask in success.items():
        case_scores = [base.col(rows[case], key).astype(float)[mask] for key in METHODS[1:]]
        previous, expanded = [scores > methods[key]['roc_cutoff'] for scores, key in zip(case_scores, METHODS[1:])]
        paired[case] = {'gained': int((expanded & ~previous).sum()), 'lost': int((previous & ~expanded).sum()),
                        'paired_scene_bootstrap': base.interval(expanded, previous, base.col(rows[case], 'scene')[mask], cfg, 256),
                        'median_score_drop': float(np.median(case_scores[0] - case_scores[1]))}
    clean_drop = (base.col(clean, base.BASELINE).astype(float) - base.col(clean, 'expanded'))[evaluation]
    count = base.col(clean, 'reference_count')[evaluation]
    return {'methods': methods, 'expanded_vs_64': paired, 'clean_median_score_drop': float(np.median(clean_drop)),
            'evaluation_reference_counts': dict(zip(*[x.tolist() for x in np.unique(count, return_counts=True)]))}


def run(settings, out):
    fit, matched, baseline = (base.resolve_path(settings[key]) for key in ('fit_run', 'matched_run', 'baseline_run'))
    cfg = {**base.load_config(fit/'config.yaml'), **settings}
    cap = cfg['reference_cap']
    if cap <= 64:
        raise ValueError('The expanded cap must exceed the baseline count')
    binding = base.load_json(fit/'input_binding.json')
    splits = base.load_json(fit/'split_manifest.json')
    verified = base.load_json(matched/'verification.json')['parent_files_sha256']
    for name in ('fit_state.pt', 'fit_reference_pool.csv'):
        if base.sha256_file(fit/name) != verified[name]:
            raise ValueError(f'Fit asset changed: {name}')
    for path in (matched, baseline):
        if base.load_json(path/'metadata.json')['status'] != 'complete':
            raise ValueError(f'Incomplete baseline: {path}')
    if base.load_json(baseline/'independent_check.json')['status'] != 'passed':
        raise ValueError('Baseline was not independently checked')
    if binding != base.load_json(matched/'input_binding.json') or splits != base.load_json(matched/'split_manifest.json'):
        raise ValueError('Fitting and scoring baselines use different inputs')
    dataset_root, checkpoint = map(base.resolve_path, (cfg['dataset_root'], cfg['checkpoint']))
    manifest_path = dataset_root/'conversion_manifest.json'
    if (base.sha256_file(checkpoint), base.sha256_file(manifest_path)) != (binding['weight_sha256'], binding['conversion_manifest_sha256']):
        raise ValueError('Model or image manifest no longer matches')
    device = base.choose_device(binding['device'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    base.validate_classifier_dataset(payload, dataset_root)
    model = base.MstarResNet18(payload).to(device).eval()
    dataset = base.MstarImages(dataset_root/'test')
    manifest = {r['output']: r for r in base.load_json(manifest_path)['records']}
    paths = [base.Path(path).relative_to(dataset_root).as_posix() for path, _ in dataset.dataset.samples]
    test_meta = [manifest[path] for path in paths]
    cases, hashes, ids = base.load_cache_groups(cfg, test_meta, dataset, binding['weight_sha256'], binding['conversion_manifest_sha256'])
    if hashes != binding['cache_files'] or ids != splits['cache_ids']:
        raise ValueError('Cached inputs no longer match')
    state = torch.load(fit/'fit_state.pt', map_location='cpu', weights_only=True)
    refs = state['features'].numpy().astype(float)
    pool = base.read_rows(fit/'fit_reference_pool.csv')
    labels, scenes = base.col(pool, 'label').astype(int), base.col(pool, 'parent_scene')
    if len(refs) != len(pool):
        raise ValueError('Reference features and metadata are misaligned')
    solver = base.OfflineSimplex(cfg['solver'])
    out_rows, replay_error = {}, 0.0
    tolerance = 2 * cfg['solver']['max_gap']
    for group in ('test_clean', *cfg['primary_cases']):
        previous = base.read_rows(baseline/f'{group}_scores.csv')
        group_ids = list(range(len(paths))) if group == 'test_clean' else ids
        if [int(r['test_id']) for r in previous] != group_ids:
            raise ValueError('Input is not in baseline order')
        for i, row in zip(group_ids, previous):
            path = paths[i]
            label = dataset.dataset.samples[i][1]
            if (row['path'], int(row['label']), row['scene']) != (path, label, manifest[path]['parent_scene']):
                raise ValueError(f'Baseline image does not match: {path}')
            if group == 'test_clean' and base.sha256_file(dataset_root/path) != manifest[path]['png_sha256']:
                raise ValueError(f'Clean image changed: {path}')
        batches = (base.DataLoader(dataset, batch_size=cfg['batch_size']) if group == 'test_clean'
                   else cases[group]['images'].split(cfg['batch_size']))
        feat, preds = base.features(model, batches, cfg, device)
        queries = np.stack([base.transform(x, t).numpy() for x, t in zip(feat, state['transforms'])], axis=1).astype(float)
        shortlist = np.load(baseline/f'{group}_selected.npy')[:, :64]
        with np.load(matched/f'{group}_references.npz') as stored:
            if not np.array_equal(shortlist, stored[base.BASELINE]):
                raise ValueError('Stored nearest 64 reference lists disagree')
        rows = []
        for q, pred, old, near64 in zip(queries, preds, previous, shortlist, strict=True):
            if pred != int(old['pred']):
                raise ValueError('Prediction differs from baseline')
            eligible = np.flatnonzero((labels == pred) & (scenes != old['scene']))
            ordered = eligible[np.argsort(np.square(refs[eligible] - q).mean(axis=(1, 2)), kind='stable')]
            chosen = ordered[:cap]
            if not np.array_equal(ordered[:64], near64):
                raise ValueError('The frozen nearest 64 are not the first 64 references')
            row = {key: old[key] for key in ('test_id', 'path', 'scene', 'label', 'pred', *METHODS[:2])}
            row['reference_count'] = len(chosen)
            row['expanded'] = solver.score(refs[chosen].transpose(1, 0, 2), q, cfg['eta'])[0]
            if row['expanded'] > float(old[base.BASELINE]) + tolerance:
                raise ValueError('The expanded feasible set must include the baseline solution')
            if len(rows) < 3:
                replay = solver.score(refs[near64].transpose(1, 0, 2), q, cfg['eta'])[0]
                replay_error = max(replay_error, abs(replay - float(old[base.BASELINE])))
            rows.append(row)
            if len(rows) % 600 == 0:
                print(f'{group}: {len(rows)}/{len(previous)}', flush=True)
        base.write_csv(out/f'{group}_scores.csv', rows)
        out_rows[group] = rows
        print(f'{group}: complete ({len(rows)})', flush=True)
    if replay_error > tolerance:
        raise ValueError('Baseline QP score replay differed')
    base.save_json(out/'summary.json', summarize(out_rows, splits, cfg))
    base.save_json(out/'verification.json', {'status': 'passed', 'qp_count': solver.solved, 'max_gap': solver.worst_gap,
                   'baseline_replay_max_error': replay_error, 'verified_inputs': {key: len(rows) for key, rows in out_rows.items()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_v3_reference_cap256.yaml')
    settings = base.load_config(parser.parse_args().config)
    out = base.create_run(settings, 'mstar-reference-cap256')
    print(f'RUN_DIR={out}', flush=True)
    try:
        torch.set_num_threads(4)
        with base.threadpool_limits(limits=1):
            run(settings, out)
    except Exception as exc:
        base.finish_run(out, 'failed', error=str(exc))
        raise
    base.finish_run(out, 'complete')
