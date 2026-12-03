"""Fit MSTAR detectors and evaluate saved paired test samples."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch
from sklearn.metrics import roc_curve

from advdetect.attacks import build_attack
from advdetect.datasets.cifar import stratified_partition
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.detectors.baselines.msp import MSPDetector
from advdetect.detectors.baselines.sar import (
    EnergyDetector, FeatureSqueezingDetector, LIDDetector, MahalanobisDetector, linear_score,
)
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.comparison import (
    FeatureView, SharedReferenceScore, collect, fit_lr, lid_vectors, lr_scores, md_vectors,
)
from research.r015_sar_benchmark.dofa import DoFADetector
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_evaluation_cache(config, root, classes, images, labels, entries):
    cache = resolve_path(config['evaluation_cache'])
    metadata = read_json(cache / 'metadata.json')
    if metadata['status'] != 'complete':
        raise ValueError('Evaluation cache is incomplete')
    binding = read_json(cache / 'inputs.json')
    if (binding['split'] != 'test' or binding['conversion_manifest_sha256'] != sha256_file(root / 'conversion_manifest.json')
            or classes != binding['class_names'] or entries != binding['samples']):
        raise ValueError('Evaluation cache data identity differs')
    expected = {(model, load_config(path)['attack']['name'], budget)
                for model in config['checkpoints'] for path in config['attack_configs'] for budget in config['epsilon_pixels']}
    rows = read_json(cache / 'summary.json')
    if len(rows) != len(expected) or {(r['model'], r['attack']['name'], r['epsilon_pixels']) for r in rows} != expected:
        raise ValueError('Evaluation cache does not have the requested model/attack/budget combinations')
    groups = {name: [] for name in config['checkpoints']}
    for row in rows:
        token = f"{row['attack']['name']}_{row['epsilon_pixels']}_255"
        folder = cache / row['model'] / token
        checkpoint = resolve_path(config['checkpoints'][row['model']])
        if sha256_file(checkpoint) != row['checkpoint_sha256']:
            raise ValueError(f'Checkpoint differs for {row["model"]}')
        data, stats = folder / 'adv_images.npy', folder / 'scores.npz'
        if sha256_file(data) != row['adv_sha256'] or sha256_file(stats) != row['scores_sha256']:
            raise ValueError(f'Changed evaluation cache {folder}')
        cached = np.load(data, mmap_mode='r', allow_pickle=False)
        if cached.shape != tuple(images.shape) or cached.dtype != np.float32:
            raise ValueError(f'Wrong cache shape or type {folder}')
        with np.load(stats, allow_pickle=False) as scores:
            np.testing.assert_array_equal(scores['labels'], labels.numpy())
            np.testing.assert_array_equal(scores['sample_ids'], np.arange(len(labels)))
            groups[row['model']].append((token, data, scores['clean_predictions'], scores['adv_predictions']))
    return groups


def stratified_ids(labels, count, seed):
    selected, _ = stratified_partition(labels.numpy(), count, seed)
    return torch.tensor(sorted(selected))


def make_fit_pairs(view, images, labels, logits, ids, config, seed):
    correct = logits.argmax(1).cpu()[ids] == labels[ids]
    ids = ids[correct]
    clean, truth = images[ids], labels[ids].to(images.device)
    attack = build_attack(view.model, load_config(config['supervised_fit_attack'])['attack'])
    seed_everything(seed)
    perturbed = torch.cat([attack(x, y).detach() for x, y in
                           zip(clean.split(config['batch_size']), truth.split(config['batch_size']), strict=True)])
    with torch.no_grad():
        success = torch.cat([view(batch).argmax(1) for batch in perturbed.split(config['batch_size'])]) != truth
    kept = ids[success.cpu()]
    if not len(kept):
        raise ValueError('No successful examples in the supervised development pool')
    clean, perturbed = clean[success], perturbed[success]
    return kept, clean, perturbed


def fit_detectors(view, data, config, directory):
    train_images, train_labels, selection_images, selection_labels = data
    batch_size, seed = config['batch_size'], config['seed']
    device = train_images.device
    methods = config['methods']
    train = collect(view, train_images, batch_size)
    selection = collect(view, selection_images, batch_size)
    models, state = {}, {}
    if 'LR' in methods:
        models['LR'], history = fit_lr(train, selection, train_labels, selection_labels, config['lr'], seed, device)
        state['LR'] = {key: value.cpu() for key, value in models['LR'].state_dict().items()}
        save_json(directory / 'lr_history.json', history)
        print(f'  LR trained, best validation MSE {min(row["selection_mse"] for row in history):.6g}', flush=True)
    if 'MD' in methods:
        md = MahalanobisDetector(view, **config['md'])
        md.fit_features([train[1][stage - 1] for stage in md.stages], train_labels, len(view.model.classes))
        md.scales = md_vectors(train[1], md, device).mean(0).clamp_min(1e-6)
        state['MD'] = {'means': md.means, 'precisions': md.precisions, 'scales': md.scales}
        models['MD'] = md
    if 'CSRD' in methods:
        csrd = SharedReferenceScore(train[1], train_labels, len(view.model.classes), config['csrd'], seed)
        state['CSRD'] = {'reference_ids': csrd.ids, 'transforms': csrd.transforms}
        models['CSRD'] = csrd
    if 'LID' in methods or 'DoFA' in methods:
        fit_ids = stratified_ids(train_labels, config['supervised_fit_size'], seed + 1)
        fit_ids, zeros, ones = make_fit_pairs(view, train_images, train_labels, train[0], fit_ids, config, seed + 2)
        print(f'  Supervised fit pairs {len(fit_ids)}', flush=True)
        state['supervised_fit_ids'] = fit_ids
        paired = torch.cat([zeros, ones])
        fit_target = np.repeat([0, 1], len(zeros))
        if 'LID' in methods:
            lid_config = config['lid']
            lid = LIDDetector(view, lid_config['stages'], lid_config['neighbors'])
            candidates = torch.tensor(np.setdiff1d(np.arange(len(train_labels)), fit_ids.numpy()))
            reference = candidates[torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))[
                :lid_config['reference_count']]]
            lid.references = [train[1][stage - 1][reference].to(device) for stage in lid.stages]
            fit_features = collect(view, paired, batch_size)[1]
            lid.fit_linear(lid_vectors(fit_features, lid, device), fit_target, seed)
            state['LID'] = {'reference_ids': reference, 'mean': lid.mean, 'std': lid.std,
                            'weight': lid.weight, 'bias': lid.bias}
            models['LID'] = lid
        if 'DoFA' in methods:
            dofa = DoFADetector(view, config['dofa'])
            selection_ids = stratified_ids(selection_labels, config['supervised_selection_size'], seed + 3)
            selection_ids, dev_clean, dev_perturbed = make_fit_pairs(
                view, selection_images, selection_labels, selection[0], selection_ids, config, seed + 4)
            history = dofa.fit_search(paired.cpu(), fit_target, torch.cat([dev_clean, dev_perturbed]).cpu(),
                                      np.repeat([0, 1], len(dev_clean)), seed, device)
            state['DoFA'] = {'scan': dofa.scan, 'mean': dofa.mean, 'std': dofa.std,
                             'weight': dofa.weight, 'bias': dofa.bias, 'selection_positions': selection_ids}
            save_json(directory / 'dofa_search.json', history)
            models['DoFA'] = dofa
    torch.save(state, directory / 'detectors.pt')
    return models


@torch.no_grad()
def score(view, images, fitted, config):
    batch_size, device = config['batch_size'], images.device
    logits, stages, vectors, targets = collect(view, images, batch_size)
    predictions = logits.argmax(1)
    values = {}
    for name in config['methods']:
        if name == 'MSP':
            detector = MSPDetector(view)
            values[name] = torch.cat([detector.score(batch).cpu() for batch in images.split(batch_size)])
        elif name == 'ED':
            detector = EnergyDetector(view)
            values[name] = torch.cat([detector(batch)[1].cpu() for batch in images.split(batch_size)])
        elif name == 'FS':
            detector = FeatureSqueezingDetector(view, **config['fs'])
            values[name] = torch.cat([detector(batch)[1].cpu() for batch in images.split(batch_size)])
        elif name == 'LR':
            values[name] = lr_scores(fitted[name], vectors, targets, batch_size)
        elif name == 'MD':
            detector = fitted[name]
            values[name] = (md_vectors(stages, detector, device) / detector.scales).mean(1)
        elif name == 'LID':
            detector = fitted[name]
            values[name] = linear_score(lid_vectors(stages, detector, device), detector.mean,
                                        detector.std, detector.weight, detector.bias)
        elif name == 'DoFA':
            values[name] = torch.cat([fitted[name](batch)[1].cpu() for batch in images.split(batch_size)])
        elif name == 'CSRD':
            values[name] = fitted[name].score(stages, predictions, batch_size)
        else:
            raise ValueError(f'Unknown detector {name}')
    return predictions.cpu().numpy(), {key: value.numpy() for key, value in values.items()}


def empirical_tpr(clean, attack, target_fpr):
    truth = np.r_[np.zeros(len(clean)), np.ones(len(attack))]
    fpr, tpr, _ = roc_curve(truth, np.r_[clean, attack], drop_intermediate=False)
    return float(tpr[fpr <= target_fpr].max())


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config, output):
    torch.set_num_threads(config['cpu_threads'])
    device = choose_device(config['device'])
    seed_everything(config['seed'])
    root, classes, test, test_labels, test_entries = read_data({**config, 'split': 'test'})
    _, train_classes, train, train_labels, train_entries = read_data({**config, 'split': 'train'})
    _, val_classes, val, val_labels, val_entries = read_data({**config, 'split': 'val'})
    if classes != train_classes or classes != val_classes:
        raise ValueError('Class order differs by split')
    calibration, selection = stratified_partition(val_labels.numpy(), config['calibration_size'], config['seed'])
    calibration, selection = sorted(calibration), sorted(selection)
    save_json(output / 'split_manifest.json', {'train': train_entries, 'selection': [val_entries[i] for i in selection],
                                               'calibration': [val_entries[i] for i in calibration], 'test': test_entries})
    groups = load_evaluation_cache(config, root, classes, test, test_labels, test_entries)
    train, val, test = train.to(device), val.to(device), test.to(device)
    rows = []
    for name, reference in config['checkpoints'].items():
        print(f'{name} fitting', flush=True)
        directory = output / name
        directory.mkdir()
        weights = resolve_path(reference)
        payload = torch.load(weights, map_location='cpu', weights_only=True)
        validate_classifier_dataset(payload, root)
        model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        if classes != model.classes:
            raise ValueError(f'Classifier class order differs for {name}')
        view = FeatureView(model, config['features'][name]).eval()
        with torch.no_grad():
            torch.testing.assert_close(view.forward_with_stages(train[:8])[0], model(train[:8]), rtol=0, atol=0)
        fitted = fit_detectors(view, (train, train_labels, val[selection], val_labels[selection]), config, directory)
        print(f'{name} calibration and clean test', flush=True)
        val_pred, val_scores = score(view, val[calibration], fitted, config)
        clean_pred, clean_scores = score(view, test, fitted, config)
        thresholds = {method: calibrate_threshold(values, config['target_fpr']) for method, values in val_scores.items()}
        save_json(directory / 'calibration.json', thresholds)
        np.savez_compressed(directory / 'clean_scores.npz', clean_predictions=clean_pred,
                            calibration_predictions=val_pred, labels=test_labels.numpy(),
                            **{f'{key}_test': value for key, value in clean_scores.items()},
                            **{f'{key}_calibration': value for key, value in val_scores.items()})
        for token, path, expected_clean, expected_adv in groups[name]:
            print(f'{name} scoring {token}', flush=True)
            np.testing.assert_array_equal(clean_pred, expected_clean)
            images = torch.from_numpy(np.load(path, allow_pickle=False)).to(device)
            adv_pred, adv_scores = score(view, images, fitted, config)
            np.testing.assert_array_equal(adv_pred, expected_adv)
            np.savez_compressed(directory / f'{token}_scores.npz', predictions=adv_pred, **adv_scores)
            labels = test_labels.numpy()
            clean_correct = clean_pred == labels
            success = clean_correct & (adv_pred != labels)
            for method in config['methods']:
                clean, adv = clean_scores[method], adv_scores[method]
                metric = detection_metrics(clean, adv, clean_pred, adv_pred, labels, thresholds[method])
                metric['tpr_at_empirical_test_fpr'] = empirical_tpr(
                    clean[clean_correct], adv[success], config['target_fpr'])
                metric['calibration_fpr'] = thresholds[method]['empirical_calibration_fpr']
                metric['clean_fpr_correct'] = float((clean[clean_correct] > metric['threshold']).mean())
                rows.append({'model': name, 'method': method, 'attack': token, **metric})
            save_json(output / 'metrics.json', rows)
            write_csv(output / 'metrics.csv', rows)
        if 'CSRD' in fitted:
            save_json(directory / 'numerical_audit.json', {'max_csrd_gap': fitted['CSRD'].max_gap})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/sar_benchmark/mstar_v3_detector_comparison.yaml')
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    output = create_run(config, 'mstar-detectors')
    print(f'RUN_DIR={output}', flush=True)
    try:
        run(config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', runner_sha256=sha256_file(Path(__file__)))


if __name__ == '__main__':
    main()
