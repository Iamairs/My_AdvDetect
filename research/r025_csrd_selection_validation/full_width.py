"""Evaluate full pooled feature vectors on locked MSTAR CSRD layer layouts."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from metric_ablation import (
    CONDITIONS, Bank, create_run, finish_run, load_config, model_inputs, prior_run,
    read_json, resolve_path, save_json, sha256_file,
)


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_full_width.yaml'
METHODS = ('full_channel_z', 'full_layer_rms', 'full_pca_z')


def standardizations(reference, query, ids, floor):
    normal = torch.from_numpy(reference)
    mean = normal.mean(0)
    std = normal.std(0, unbiased=False)
    ref = (normal - mean)[ids]
    x = torch.from_numpy(query) - mean
    rms = std.square().mean().sqrt().clamp_min(floor)
    _, singular, vectors = torch.linalg.svd(normal.double() - mean.double(), full_matrices=False)
    cutoff = singular[0] * max(normal.shape) * torch.finfo(singular.dtype).eps
    rank = int((singular > cutoff).sum())
    if rank == 0:
        raise ValueError('A chosen layer has no nonconstant directions')
    basis = vectors[:rank].T.float()
    projected_std = ((normal - mean) @ basis).std(0, unbiased=False)
    ratio = projected_std.clamp_min(floor)
    return {
        'full_channel_z': (ref / std.clamp_min(floor), x / std.clamp_min(floor)),
        'full_layer_rms': (ref / rms, x / rms),
        'full_pca_z': ((ref @ basis) / ratio, (x @ basis) / ratio),
    }, dict(channels=ref.shape[-1], pca_rank=rank, channel_floor=int((std < floor).sum()),
            pca_floor=int((projected_std < floor).sum()))


def fit_score(parts, predictions, config):
    """Equal layer contributions even when their coordinate counts differ."""
    start = perf_counter()
    dims = [values.shape[1] for _, values in parts]
    width = sum(dims)
    scale = [np.sqrt(width / (len(dims) * d)) for d in dims]
    references = torch.cat([r * s for (r, _), s in zip(parts, scale, strict=True)], dim=-1).double()
    bank = Bank.fit(references, config['detector']['eta'], config['detector']['gap_limit'], prior_run.CertifiedSimplexQP)
    l2, l1 = np.empty(len(predictions)), np.empty(len(predictions))
    batch_size = config['solver_batch_size']
    for label in np.unique(predictions):
        order = np.flatnonzero(predictions == label)
        reference = bank.references[label]
        for start_row in range(0, len(order), batch_size):
            rows = order[start_row:start_row + batch_size]
            x = torch.cat([q[rows] * s for (_, q), s in zip(parts, scale, strict=True)], dim=1).double()
            cls = torch.full((len(rows),), int(label), dtype=torch.long)
            value, weights = bank.min_score(bank.gram[cls], (x @ reference.T) / width, x.square().mean(1), cls)
            error = (x - weights @ reference).abs().split(dims, dim=1)
            l1[rows] = torch.stack([block.mean(1) / s for block, s in zip(error, scale, strict=True)]).mean(0).numpy()
            l2[rows] = value.numpy()
    return {'l2': l2, 'l1_rescore': l1}, dims, perf_counter() - start


def evaluate(model, config, output):
    previous = resolve_path(config['previous_sweep'])
    fixed = resolve_path(config['baseline_runs'][model])
    saved = read_json(previous / f'{model}_lock.json')
    paths = saved['orders']['diverse'][:max(config['layer_counts'])]
    orders, points, train, ids, query, _, classes, labels, scenes, mismatches = model_inputs(
        model, fixed, config, output, locked_layout={'diverse': paths})
    source = read_json(output / f'{model}_lock.json')
    for key in ('reference_ids', 'checkpoint_sha256', 'detector_sha256', 'split_sha256'):
        if source[key] != saved[key]:
            raise ValueError(f'Frozen input binding differs for {model}: {key}')
    with np.load(previous / f'{model}_scores.npz', allow_pickle=False) as historic:
        np.testing.assert_array_equal(labels, historic['labels'])
        np.testing.assert_array_equal(classes[1:], historic['predictions'])
        np.testing.assert_array_equal(classes[0], historic['calibration_predictions'])
    coords, shapes = {}, {}
    for i in orders['diverse']:
        coords[i], shapes[points[i].path] = standardizations(train[i], query.pop(i), ids,
                                                              config['standard_deviation_floor'])
    results = dict(labels=labels, scenes=np.asarray(scenes), predictions=np.stack(classes[1:]),
                   calibration_predictions=classes[0], split_offsets=np.cumsum([len(v) for v in classes[:-1]]))
    records = []
    predictions = np.concatenate(classes)
    for layers in config['layer_counts']:
        chosen = orders['diverse'][:layers]
        for method in METHODS:
            print(f'{model}: {layers} layers, {method}', flush=True)
            scores, dims, seconds = fit_score([coords[i][method] for i in chosen], predictions, config)
            for metric, values in scores.items():
                key = f'{layers}_{method}_{metric}'
                results[key] = values
                records.append(dict(key=key, method=method, metric=metric, layers=layers,
                                    dimensions=dims, width=sum(dims), score_seconds=seconds))
    np.savez_compressed(output / f'{model}_scores.npz', **results)
    save_json(output / f'{model}_variants.json', dict(variants=records, layer_shapes=shapes, replay=mismatches,
                                                     source_lock_sha256=sha256_file(previous / f'{model}_lock.json')))
    print(f'{model}: saved {len(records)} full-width variants', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    previous = resolve_path(config['previous_sweep'])
    if read_json(previous / 'metadata.json')['status'] != 'complete':
        raise ValueError('Expected a complete frozen sweep')
    output = create_run(config, 'mstar-csrd-full-width')
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(2)
    try:
        with threadpool_limits(limits=2):
            for model in config['baseline_runs']:
                evaluate(model, config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', models=list(config['baseline_runs']), conditions=list(CONDITIONS))


if __name__ == '__main__':
    main()
