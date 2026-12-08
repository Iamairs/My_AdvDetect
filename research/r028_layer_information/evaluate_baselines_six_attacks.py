"""Replay fitted MSTAR baselines with the six-attack CSRD evaluation split and labels."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch

from evaluate_six_attacks import (
    auc, choose_device, create_run, finish_run, folds, load_benchmark, load_config, measure,
    read_cache, read_json, resolve_path, save_json, sha256_file, summarize, write_rows,
)
from advdetect.detectors.baselines.lr import upstream
from advdetect.detectors.baselines.sar import LIDDetector, MahalanobisDetector, linear_score, stage_features
from research.r015_sar_benchmark.comparison import FeatureView
from research.r015_sar_benchmark.dofa import DoFADetector, scan_regions
from research.r028_layer_information.extract import read_data
from scripts.studies.sar_benchmark.evaluate_detectors import score as baseline_score


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_baselines_six_attacks.yaml'


def restore_detectors(view, state, config, split):
    device = next(view.parameters()).device
    lr_state = state['LR']
    hidden, inputs = lr_state['net.0.weight'].shape
    outputs = lr_state['net.4.bias'].numel()
    if hidden != config['lr']['hidden_dim']:
        raise ValueError('Stored LR hidden size disagrees with the configuration')
    lr = upstream().LayerRegressionMLP(inputs, outputs, hidden).to(device)
    lr.load_state_dict(lr_state)
    lr.eval().requires_grad_(False)

    md = MahalanobisDetector(view, **config['md'])
    for key in ('means', 'precisions', 'scales'):
        setattr(md, key, state['MD'][key])

    lid_config = config['lid']
    lid = LIDDetector(view, lid_config['stages'], lid_config['neighbors'])
    _, _, train, _, records = read_data({**config, 'split': 'train'})
    refs = state['LID']['reference_ids']
    if records != split['train'] or len(refs) != lid_config['reference_count']:
        raise ValueError('LID reference set differs from the training manifest')
    with torch.no_grad():
        pieces = [stage_features(view, batch.to(device), lid.stages)[1]
                  for batch in train[refs].split(config['batch_size'])]
        lid.references = [torch.cat(batches) for batches in zip(*pieces, strict=True)]
    dofa = DoFADetector(view, config['dofa'], scan=state['DoFA']['scan'])
    for detector, key in ((lid, 'LID'), (dofa, 'DoFA')):
        for parameter in ('mean', 'std', 'weight', 'bias'):
            setattr(detector, parameter, state[key][parameter])
    return {'LR': lr, 'MD': md, 'LID': lid, 'DoFA': dofa}


@torch.no_grad()
def score(view, fitted, config, images):
    device = next(view.parameters()).device
    out = {name: [] for name in [*config['methods'], 'DoFA']}
    count = config['batch_size']
    for offset in range(0, len(images), count):
        batch = images[offset:offset + count]
        if not torch.is_tensor(batch):
            batch = torch.from_numpy(batch.copy())
        batch = batch.to(device)
        _, light = baseline_score(view, batch, fitted, config)
        dofa = fitted['DoFA']
        light['DoFA'] = linear_score(dofa.vector(batch), dofa.mean, dofa.std, dofa.weight, dofa.bias).cpu().numpy()
        for name, values in light.items():
            out[name].append(values)
    return {name: np.concatenate(parts) for name, parts in out.items()}


def score_model(config, output, name):
    start = perf_counter()
    settings = config['baseline_replay']
    pair_run = resolve_path(settings['paired_csrd_run'])
    pair_audit = read_json(pair_run / f'{name}_audit.json')
    previous, baseline, split, checkpoint, model, validation, clean, labels, groups = load_benchmark(
        config, name, choose_device(config['device']),
    )
    extra_root = resolve_path(config['six_attacks']['extra_cache'])
    model_sha = sha256_file(checkpoint)
    dataset_sha = sha256_file(resolve_path(config['dataset_root']) / 'conversion_manifest.json')
    state_path = previous / name / 'detectors.pt'
    state_sha = sha256_file(state_path)
    if (model_sha != pair_audit['checkpoint_sha256'] or dataset_sha != pair_audit['dataset_sha256'] or
            state_sha != pair_audit['reference_sha256']):
        raise ValueError('Classifiers, detectors or data differ from the paired CSRD experiment')
    binding = read_json(extra_root / 'inputs.json')
    if binding['samples'] != split['test'] or binding['class_names'] != model.classes:
        raise ValueError('Evaluation cache has different held-out samples')

    methods = settings['methods']
    view = FeatureView(model, baseline['features'][name]).eval()
    baseline['methods'] = [m for m in methods if m != 'DoFA']
    baseline['batch_size'] = settings['batch_size']
    checkpoint_state = torch.load(state_path, map_location='cpu', weights_only=True, mmap=True)
    fitted = restore_detectors(view, checkpoint_state, baseline, split)
    scan = fitted['DoFA'].scan
    print(f'{name}: restored five baselines, DoFA uses {len(scan_regions(128, 128, *scan[:3]))} masks', flush=True)
    audit = dict(checkpoint_sha256=model_sha, dataset_sha256=dataset_sha, detectors_sha256=state_sha,
                 csrd_score_sha256=sha256_file(pair_run / f'{name}_scores.npz'), dofa_scan=scan, timing={})
    rows = []
    standard = [group[0] for group in groups]
    with (np.load(pair_run / f'{name}_scores.npz', allow_pickle=False) as paired,
          np.load(previous / name / 'clean_scores.npz', allow_pickle=False) as archived):
        np.testing.assert_array_equal(labels, paired['labels'])
        np.testing.assert_array_equal(labels, archived['labels'])
        scenes, clean_pred = paired['scenes'], paired['clean_pred']
        partitions = list(folds(labels, scenes, config['selection_rules']))
        np.testing.assert_array_equal(np.sort(np.concatenate([test for _, _, test, _ in partitions])),
                                      np.arange(len(labels)))
        cal17 = score(view, fitted, baseline, validation[[row['id'] for row in split['calibration']]])
        started = perf_counter()
        clean_scores = score(view, fitted, baseline, clean)
        audit['timing']['clean'] = perf_counter() - started
        # Compare archived Linux scores with local replay without mixing platforms in evaluation.
        audit['clean_replay'] = {}
        for method in methods:
            expected = archived[f'{method}_test']
            error = np.abs(clean_scores[method] - expected)
            correlation = float(spearmanr(clean_scores[method], expected).statistic)
            if not (np.isfinite(error).all() and correlation > .99):
                raise ValueError(f'{name}/{method}: archived score ordering was not reproduced')
            audit['clean_replay'][method] = dict(max_abs_error=float(error.max()), mean_abs_error=float(error.mean()),
                                                  spearman=correlation)
        print(f'{name}: clean scoring took {audit["timing"]["clean"]:.1f}s', flush=True)

        store = dict(labels=labels, scenes=scenes, clean_pred=clean_pred,
                     **{f'{m}_clean': clean_scores[m] for m in methods}, **{f'{m}_cal17': cal17[m] for m in methods})
        for condition in [*standard, *config['six_attacks']['extra_conditions']]:
            started = perf_counter()
            root = resolve_path(baseline['evaluation_cache']) if condition in standard else extra_root
            folder = root / name / condition
            manifest = read_json(folder / 'manifest.json')
            recorded = pair_audit['conditions'][condition]
            if (manifest['adv_sha256'] != recorded['image_sha256'] or
                    manifest['scores_sha256'] != recorded['cached_prediction_sha256']):
                raise ValueError('Evaluation images differ from the paired CSRD experiment')
            images, _ = read_cache(folder, manifest, labels, name, model_sha, condition)
            scores = score(view, fitted, baseline, images)
            predicted, success = paired[f'{condition}_pred'], paired[f'{condition}_success']
            np.testing.assert_array_equal(success, (clean_pred == labels) & (predicted != labels))
            store[f'{condition}_success'] = success
            for method in methods:
                store[f'{method}_{condition}'] = scores[method]
                for fold, (_, cal, test, _) in enumerate(partitions):
                    normal, changed, eligible = clean_scores[method][test], scores[method][test], success[test]
                    stats, _, _ = measure(normal, changed, clean_scores[method][cal], cal17[method], eligible)
                    np.testing.assert_allclose(stats['auroc'], auc(normal, changed[eligible]), rtol=0, atol=1e-12)
                    rows.append(dict(model=name, budget='baseline', suite='six_attacks', method=method, fold=fold,
                                     repeat=0, condition=condition, **stats))
            audit['timing'][condition] = perf_counter() - started
            print(f'{name} / {condition}: five baselines scored in {audit["timing"][condition]:.1f}s', flush=True)
    audit['seconds'] = perf_counter() - start
    np.savez_compressed(output / f'{name}_scores.npz', **store)
    save_json(output / f'{name}_audit.json', audit)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    if read_json(resolve_path(config['baseline_replay']['paired_csrd_run']) / 'metadata.json')['status'] != 'evaluation_complete':
        raise ValueError('The matched CSRD run must be complete')
    output = create_run(config, 'mstar-baselines-six-attacks')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(config['selection_rules']['cpu_threads'])
    rows = []
    try:
        for name in config['six_attacks']['models']:
            rows.extend(score_model(config, output, name))
            by_condition, by_model, _, _ = summarize(rows)
            write_rows(output / 'metrics.csv', rows)
            write_rows(output / 'by_condition.csv', by_condition)
            write_rows(output / 'by_model.csv', by_model)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', rows=len(rows), conditions=len(by_condition))


if __name__ == '__main__':
    main()
