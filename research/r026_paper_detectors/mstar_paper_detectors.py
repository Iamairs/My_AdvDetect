"""Evaluate independent detection scores on the existing MSTAR benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.mixture import GaussianMixture
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.detectors.proposed.jad import JADDetector
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.sar_benchmark.evaluate_detectors import (
    empirical_tpr, load_evaluation_cache, read_json, write_csv,
)
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


def load_benchmark(config, name, device):
    previous = resolve_path(config['baseline_runs'][name])
    baseline = load_config(previous / 'config.yaml')
    baseline['dataset_root'] = config['dataset_root']
    baseline['checkpoints'] = {
        model: str(Path(config['checkpoint_dir']) / Path(path).name)
        for model, path in baseline['checkpoints'].items()
    }
    manifest = read_json(previous / 'split_manifest.json')
    root, classes, val, _, val_rows = read_data({**baseline, 'split': 'val'})
    if sorted(manifest['selection'] + manifest['calibration'], key=lambda row: row['id']) != val_rows:
        raise ValueError('Validation rows differ from the existing benchmark')
    checkpoint = resolve_path(baseline['checkpoints'][name])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    validate_classifier_dataset(payload, root)
    model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if model.classes != classes:
        raise ValueError('Classifier class order differs from the benchmark')
    _, test_classes, test, labels, test_rows = read_data({**baseline, 'split': 'test'})
    if test_rows != manifest['test'] or test_classes != classes:
        raise ValueError('Test rows differ from the existing benchmark')
    groups = load_evaluation_cache(baseline, root, classes, test, labels, test_rows)[name]
    return previous, baseline, manifest, checkpoint, model, val, test, labels.numpy(), groups


@torch.inference_mode()
def score_batches(detector, batches, device):
    return np.concatenate([detector.score(batch.to(device, memory_format=torch.channels_last))
                           .cpu().numpy() for batch in batches])


def summarize(name, method, condition, clean, adv, clean_pred, adv_pred, labels, calibration):
    correct = clean_pred == labels
    success = correct & (adv_pred != labels)
    target = calibration['target_fpr']
    metrics = detection_metrics(clean, adv, clean_pred, adv_pred, labels, calibration)
    metrics['tpr_at_empirical_test_fpr'] = empirical_tpr(clean[correct], adv[success], target)
    tau = float('inf') if calibration['threshold'] is None else calibration['threshold']
    metrics['clean_fpr_correct'] = float((clean[correct] > tau).mean())
    metrics['calibration_fpr'] = calibration['empirical_calibration_fpr']
    return dict(model=name, method=method, attack=condition, **metrics)


class AVCDShiftScore:
    """DDAP equations 13–16 as an isolated, pre-purification detector."""

    def __init__(self, classifier, config, name):
        self.classifier = classifier
        self.layer, self.layout = config['layers'][name]
        self.channel_features = None
        classifier.backbone.get_submodule(self.layer).register_forward_hook(self.capture)
        self.distribution = GaussianMixture(
            n_components=config['components'], covariance_type=config['covariance'],
            reg_covar=config['covariance_floor'], max_iter=config['max_iterations'],
            random_state=config['seed'],
        )

    def capture(self, _module, _arguments, feature):
        if self.layout == 'channels_first':
            feature = feature.amax(dim=(2, 3))
        elif self.layout == 'channels_last':
            feature = feature.amax(dim=(1, 2))
        else:
            feature = feature[:, 1:, :].amax(dim=1)
        self.channel_features = feature

    def descriptors(self, images):
        self.classifier(images)
        return self.channel_features

    @torch.inference_mode()
    def fit(self, train, config, batch_size, device):
        rng = torch.Generator().manual_seed(config['seed'])
        fit = []
        for batch in train.split(batch_size):
            noisy = (batch + config['noise_std'] * torch.randn(batch.shape, generator=rng)).clamp(0, 1)
            fit.append(self.descriptors(batch.to(device, memory_format=torch.channels_last)).cpu())
            fit.append(self.descriptors(noisy.to(device, memory_format=torch.channels_last)).cpu())
        fit = torch.cat(fit).numpy().astype(np.float64)
        self.distribution.fit(fit)
        if not self.distribution.converged_:
            raise ValueError('AVCD mixture estimation did not converge')
        losses = -self.distribution.score_samples(fit)
        self.mean, self.std = float(losses.mean()), float(losses.std())
        if self.std <= 0:
            raise ValueError('AVCD reference negative log likelihood has zero variance')

    def state(self):
        return dict(layer=self.layer, layout=self.layout, mean=self.mean, std=self.std,
                    converged=bool(self.distribution.converged_), iterations=self.distribution.n_iter_)

    def score(self, images):
        features = self.descriptors(images).cpu().numpy().astype(np.float64)
        negative_log_likelihood = -self.distribution.score_samples(features)
        return torch.from_numpy((negative_log_likelihood - self.mean) / self.std)


def run_detector(config, name, device, output, method):
    previous, baseline, manifest, checkpoint, model, val, test, labels, groups = load_benchmark(
        config, name, device,
    )
    batch = config['batch_size']
    if method == 'JAD':
        first, last = config['jad']['layers'][name]
        detector = JADDetector(model, dict(first_layer=f'backbone.{first}', last_layer=f'backbone.{last}',
                                          jpeg_quality=config['jad']['jpeg_quality']), device)
    else:
        settings = config['avcd']
        detector = AVCDShiftScore(model, settings, name)
        _, _, train, _, train_rows = read_data({**baseline, 'split': 'train'})
        if train_rows != manifest['train']:
            raise ValueError('Training rows differ from the existing benchmark')
        detector.fit(train, settings, batch, device)
        mixture = detector.distribution
        np.savez_compressed(output / f'{name}_mixture.npz', weights=mixture.weights_,
                            means=mixture.means_, covariances=mixture.covariances_)
    calibration_ids = [row['id'] for row in manifest['calibration']]
    normal = score_batches(detector, val[calibration_ids].split(batch), device)
    calibration = calibrate_threshold(normal, config['target_fpr'])
    save_json(output / f'{name}_configuration.json', dict(
        detector=detector.state(), calibration=calibration, calibration_ids=calibration_ids,
        checkpoint_sha256=sha256_file(checkpoint), split_sha256=sha256_file(previous / 'split_manifest.json'),
        evaluation_cache=baseline['evaluation_cache'],
    ))
    clean = score_batches(detector, test.split(batch), device)
    arrays = dict(calibration=normal, clean=clean, labels=labels)
    rows = []
    for condition, path, clean_pred, adv_pred in groups:
        print(f'{name}: {method} {condition}', flush=True)
        images = np.load(path, mmap_mode='r', allow_pickle=False)
        batches = (torch.from_numpy(images[start:start + batch].copy())
                   for start in range(0, len(images), batch))
        adv = score_batches(detector, batches, device)
        arrays[condition] = adv
        rows.append(summarize(name, method, condition, clean, adv, clean_pred, adv_pred, labels, calibration))
    np.savez_compressed(output / f'{name}_scores.npz', **arrays)
    rows.extend(row for row in read_json(previous / 'metrics.json')
                if row['model'] == name and row['method'] in ('LR', 'CSRD', 'DoFA', 'FS', 'MD', 'LID'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/paper_detectors/mstar_jad.yaml')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--method', choices=['JAD', 'AVCD-score'], default='JAD')
    args = parser.parse_args()
    config = load_config(args.config)
    models = args.models or list(config['baseline_runs'])
    config['run_models'] = models
    config['run_method'] = args.method
    output = create_run(config, f'mstar-{args.method.lower()}')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(config['cpu_threads'])
    device = choose_device(config['device'])
    rows = []
    try:
        for name in models:
            print(f'{name}: loading paired benchmark', flush=True)
            rows.extend(run_detector(config, name, device, output, args.method))
            save_json(output / 'metrics.json', rows)
            fields = tuple(dict.fromkeys(key for row in rows for key in row))
            write_csv(output / 'metrics.csv', [{key: row.get(key) for key in fields} for row in rows])
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
