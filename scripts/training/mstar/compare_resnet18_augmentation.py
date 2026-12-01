"""Select a training-only MSTAR augmentation on validation, then test it and the control."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, save_json, sha256_file
from advdetect.utils.config import resolve_path


def read_run(directory, enhanced):
    run = resolve_path(directory)
    metadata = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    metrics = json.loads((run / 'final_metrics.json').read_text(encoding='utf-8'))
    history = json.loads((run / 'history.json').read_text(encoding='utf-8'))
    training = metadata['config']['training']
    if 'test' in metrics or bool(training.get('augmentation')) != enhanced or len(history) != metadata['epochs']:
        raise ValueError(f'Unexpected group or incomplete validation-only run: {run}')
    best = max(history, key=lambda row: (row['val_accuracy'], -row['val_loss']))
    if (best['epoch'], best['val_accuracy'], best['val_loss']) != (
        metrics['best_epoch'], metrics['best_validation_accuracy'], metrics['best_validation_loss'],
    ):
        raise ValueError(f'Checkpoint selection differs from validation history: {run}')
    return metadata, metrics


@torch.inference_mode()
def predictions(checkpoint, dataset, root, device):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_classifier_dataset(payload, root)
    model = MstarResNet18(payload).to(device).eval()
    if model.classes != dataset.classes:
        raise ValueError(f'Class ordering differs: {checkpoint}')
    batches = DataLoader(dataset, batch_size=32)
    return np.concatenate([model(images.to(device)).argmax(1).cpu().numpy() for images, _, _ in batches])


def measure(truth, pred, class_names):
    matrix = confusion_matrix(truth, pred, labels=np.arange(len(class_names)))
    per_class = {name: {'correct': int(matrix[i, i]), 'total': int(matrix[i].sum())}
                 for i, name in enumerate(class_names)}
    return {'correct': int((truth == pred).sum()), 'total': len(truth), 'accuracy': float((truth == pred).mean()),
            'macro_f1': float(f1_score(truth, pred, average='macro')),
            'class_order': class_names, 'confusion_matrix': matrix.tolist(), 'per_class': per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', required=True)
    parser.add_argument('--candidates', nargs='+', required=True)
    parser.add_argument('--historical', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    control_meta, control = read_run(args.control, enhanced=False)
    candidates = []
    for directory in args.candidates:
        meta, metrics = read_run(directory, enhanced=True)
        settings = {key: value for key, value in meta['config']['training'].items() if key != 'augmentation'}
        if settings != control_meta['config']['training'] or any(meta[key] != control_meta[key] for key in (
            'dataset_manifest_sha256', 'batch_size', 'epochs', 'class_names', 'normalization_mean', 'normalization_std',
        )):
            raise ValueError(f'Candidate and control training protocols differ: {directory}')
        candidates.append(metrics)
    selected = max(candidates, key=lambda item: (item['best_validation_accuracy'], -item['best_validation_loss']))
    checkpoints = {'historical': resolve_path(args.historical), 'control': Path(control['checkpoint']),
                   'selected': Path(selected['checkpoint'])}
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    selection = {'control': control, 'candidates': candidates, 'selected_run': selected['run_id'],
                 'checkpoint_sha256': {key: sha256_file(path) for key, path in checkpoints.items()}}
    save_json(out / 'validation_selection.json', selection)
    print(f"Selected validation run {selected['run_id']}", flush=True)

    root = Path(control_meta['dataset_root'])
    dataset = MstarImages(root / 'test')
    truth = np.asarray(dataset.targets)
    device = choose_device(args.device)
    outputs = {key: predictions(path, dataset, root, device) for key, path in checkpoints.items()}
    results = {key: measure(truth, pred, dataset.classes) for key, pred in outputs.items()}
    correct = {key: outputs[key] == truth for key in outputs}
    gained = int((correct['selected'] & ~correct['control']).sum())
    lost = int((correct['control'] & ~correct['selected']).sum())
    paired = {'gained': gained, 'lost': lost, 'accuracy_delta': (gained - lost) / len(truth),
              'mcnemar_exact_p': float(binomtest(gained, gained + lost).pvalue) if gained + lost else 1.0}
    save_json(out / 'test_results.json', {'models': results, 'selected_vs_control': paired})
    with (out / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'image', 'label', *outputs])
        for i, (image, label) in enumerate(dataset.dataset.samples):
            writer.writerow([i, Path(image).relative_to(root).as_posix(), label, *(value[i] for value in outputs.values())])
    for key, metrics in results.items():
        print(f"{key}: {metrics['correct']}/{metrics['total']} ({metrics['accuracy']:.2%})", flush=True)
    print(f'Paired comparison: {paired}', flush=True)


if __name__ == '__main__':
    main()
