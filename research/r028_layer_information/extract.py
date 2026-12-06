"""Freeze layer features, verified azimuth labels and existing evaluation pairs."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.swin_transformer import SwinTransformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/r027_paper_layer_selection'))

from compare import (
    choose_device, create_run, finish_run, load_benchmark, load_config, prior_run,
    read_data, read_json, resolve_path, save_json, sha256_file,
)
from advdetect.datasets.phoenix import read_header


def provenance(config, runs):
    root = resolve_path(config['dataset_root'])
    manifest_path = root / 'conversion_manifest.json'
    manifest = read_json(manifest_path)
    mapping = {row['output']: row for row in manifest['records']}
    raw_root = resolve_path(config['raw_root'])
    first = read_json(resolve_path(next(iter(config['baseline_runs'].values()))) / 'split_manifest.json')
    for name in runs:
        other = read_json(resolve_path(config['baseline_runs'][name]) / 'split_manifest.json')
        if any(first[key] != other[key] for key in ('train', 'test', 'calibration')):
            raise ValueError('The frozen benchmark splits disagree')
    result = {}
    for role in ('train', 'test'):
        rows = []
        for row in first[role]:
            record = mapping[row['path']]
            source = raw_root / record['source']
            if sha256_file(source) != record['source_sha256']:
                raise ValueError(f'Original source identity mismatch: {source}')
            header, *_ = read_header(source)
            azimuth = float(header['TargetAz'])
            if not np.isfinite(azimuth) or header.get('ParentScene') != record['parent_scene']:
                raise ValueError(f'Incorrect angle or scene binding: {source}')
            rows.append(dict(**row, source=record['source'], angle=azimuth % 360,
                             scene=record['parent_scene'], serial=record['target_serial']))
        result[role] = rows
        print(f'verified source header and IDs: {role} {len(rows)}', flush=True)
    if set(row['scene'] for row in result['train']) & set(row['scene'] for row in result['test']):
        raise ValueError('Outside-angle evaluation must use held-out scenes')
    return result, sha256_file(manifest_path)


@lru_cache(maxsize=24)
def spatial_basis(h, w, grid, device):
    """Separable low-frequency cosine modes, including the constant mode."""
    y = (torch.arange(h, device=device) + .5) * torch.pi / h
    x = (torch.arange(w, device=device) + .5) * torch.pi / w
    modes = sorted([(i, j) for i in range(min(h, grid)) for j in range(min(w, grid))],
                   key=lambda pair: (sum(pair), pair))
    basis = torch.stack([(torch.cos(i * y)[:, None] * torch.cos(j * x)).flatten() for i, j in modes], 1)
    return basis / torch.linalg.vector_norm(basis, dim=0, keepdim=True)


class Capture:
    def __init__(self, classifier, layers, anchors, options, device):
        self.classifier = classifier
        self.layers = tuple(layers)
        self.anchors = set(anchors)
        self.options, self.device = options, device
        self.prefix = int(getattr(classifier.backbone, 'num_prefix_tokens', 0))
        self.swin = isinstance(classifier.backbone, SwinTransformer)
        self.shape = {}
        self.projections = {}

    def projection(self, channels):
        if channels not in self.projections:
            count = self.options['projection_channels']
            rng = np.random.default_rng(self.options['seed'] + channels)
            matrix = rng.choice([-1., 1.], size=(count, channels)).astype(np.float32) / np.sqrt(count)
            self.projections[channels] = torch.as_tensor(matrix, dtype=torch.float32, device=self.device)
        return self.projections[channels]

    def view(self, name, tensor, full_maps):
        grid = self.options['spatial_grid']
        output = {}
        if tensor.ndim == 3:
            if full_maps and name in self.anchors and self.prefix:
                output['cls'] = tensor[:, 0]
            h, w = self.classifier.backbone.patch_embed.grid_size
            tensor = tensor[:, self.prefix:].transpose(1, 2).reshape(len(tensor), -1, h, w)
        elif tensor.ndim == 4 and self.swin:
            tensor = tensor.permute(0, 3, 1, 2)
        self.shape[name] = list(tensor.shape[1:])
        output['gap'] = tensor.flatten(2).mean(2)
        if name in self.anchors:
            batch, channels, h, w = tensor.shape
            compressed = self.projection(channels) @ tensor.flatten(2)
            output['grid'] = F.adaptive_avg_pool2d(compressed.reshape(batch, -1, h, w), (grid, grid)).flatten(1)
            if full_maps:
                output['map'] = (compressed @ spatial_basis(h, w, grid, self.device)).flatten(1)
        return output

    @torch.inference_mode()
    def collect(self, inputs, batch_size, full_maps, layers=None):
        modules = dict(self.classifier.backbone.named_modules())
        packed, active, predictions = {}, {}, []

        def hook_layer(name):
            def hook(_unit, _input, output):
                active.update({f'{kind}__{name}': values for kind, values in self.view(name, output.float(), full_maps).items()})
            return modules[name].register_forward_hook(hook)

        hooks = [hook_layer(name) for name in (layers or self.layers)]
        try:
            for start in range(0, len(inputs), batch_size):
                batch = inputs[start:start + batch_size]
                if not torch.is_tensor(batch):
                    batch = torch.from_numpy(batch.copy())
                active.clear()
                logits = self.classifier(batch.to(self.device, memory_format=torch.channels_last))
                predictions.append(logits.argmax(1).cpu().numpy())
                for key, value in active.items():
                    packed.setdefault(key, []).append(value.cpu().numpy())
        finally:
            for hook in hooks:
                hook.remove()
        return {key: np.concatenate(groups) for key, groups in packed.items()}, np.concatenate(predictions)


def chip_moments(images):
    """Brightness centroid within the center half, normalized to its width."""
    crop = images[:, 0, 32:96, 32:96]
    weight = (crop - crop.mean(dim=(1, 2), keepdim=True)).clamp_min(0)
    axis = torch.linspace(-1, 1, crop.shape[-1])
    mass = weight.sum((1, 2)).clamp_min(1e-8)
    return torch.stack([(weight.sum(1) @ axis) / mass, (weight.sum(2) @ axis) / mass], 1).numpy()


def extract_model(name, config, output, headers):
    device = choose_device(config['device'])
    previous, baseline, manifest, checkpoint, model, val, test, labels, groups = load_benchmark(config, name, device)
    _, categories, train, y, train_rows = read_data({**baseline, 'split': 'train'})
    if train_rows != manifest['train']:
        raise ValueError('Reference images differ from the project split')
    calibration_ids = [row['id'] for row in manifest['calibration']]
    points = [point.path for point in prior_run.discover(model, train[:2].to(device), len(categories)) if not point.pre]
    anchors = {'early': points[0], 'middle': points[(len(points) - 1) // 2], 'late': points[-1]}
    fixed = [baseline['features'][name]['stages'][i - 1] for i in baseline['csrd']['stages']]
    all_taps = tuple(dict.fromkeys(points + fixed))
    detector_taps = tuple(dict.fromkeys(list(anchors.values()) + fixed))
    capturer = Capture(model, all_taps, anchors.values(), config['information'], device)
    batch = config['feature_batch_size']
    references = torch.load(previous / name / 'detectors.pt', map_location='cpu', weights_only=True, mmap=True)['CSRD']['reference_ids']
    if references.shape != (len(categories), config['detector']['reference_count']) or not torch.equal(
       y[references], torch.arange(len(categories)).unsqueeze(-1).expand_as(references)):
        raise ValueError('Reference identities do not match the frozen class budget')
    with np.load(previous / name / 'clean_scores.npz', allow_pickle=False) as original:
        calibration_pred = original['calibration_predictions']
    frozen_clean = groups[0][2]
    arrays = dict(references=references.numpy(), train_labels=y.numpy(), test_labels=labels,
                  calibration_pred=calibration_pred, test_pred=frozen_clean)
    for role, images, prediction in (('train', train, None), ('test', test, frozen_clean),
                                     ('calibration', val[calibration_ids], calibration_pred)):
        print(f'{name}: {role} feature maps', flush=True)
        full_maps = role != 'calibration'
        features, replay = capturer.collect(images, batch, full_maps, None if full_maps else detector_taps)
        arrays.update({f'{role}__{key}': values for key, values in features.items()})
        if role != 'calibration':
            np.testing.assert_array_equal(arrays[f'{role}_labels'], [row['label'] for row in headers[role]])
            arrays[f'{role}_centroid'] = chip_moments(images)
        if prediction is not None:
            arrays[f'{role}_replay_diff'] = np.count_nonzero(replay != prediction)
    for condition, filename, original, predicted in groups:
        print(f'{name}: read fixed {condition} cache', flush=True)
        np.testing.assert_array_equal(original, frozen_clean)
        features, replay = capturer.collect(np.load(filename, mmap_mode='r', allow_pickle=False), batch, False,
                                           detector_taps)
        arrays.update({f'{condition}__{key}': values for key, values in features.items()})
        arrays[f'{condition}_pred'] = predicted
        arrays[f'{condition}_replay_diff'] = np.count_nonzero(replay != predicted)
    np.savez(output / f'{name}_features.npz', **arrays)
    save_json(output / f'{name}_layers.json', dict(blocks=points, anchors=anchors, fixed=fixed,
              shape=capturer.shape, conditions=[item[0] for item in groups], cache=baseline['evaluation_cache'],
              checkpoint_sha256=sha256_file(checkpoint),
              reference_state_sha256=sha256_file(previous / name / 'detectors.pt')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_csrd_layer_information.yaml')
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    config = load_config(args.config)
    config['run_models'] = args.models or list(config['baseline_runs'])
    output = create_run(config, 'mstar-csrd-layer-information')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(2)
    try:
        labels, digest = provenance(config, config['run_models'])
        save_json(output / 'identities.json', dict(**labels, conversion_manifest_sha256=digest))
        for name in config['run_models']:
            extract_model(name, config, output, labels)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
