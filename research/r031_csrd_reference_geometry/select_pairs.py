"""Lock two-layer CSRD layouts using only clean training features and reference identities."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/r029_selection_rules'))

from extract import create_run, finish_run, load_config, read_json, resolve_path, save_json, sha256_file
from score import Bank, fit_transform, normalized_cka, prior_run, transform


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_reference_geometry.yaml'
VARIANTS = ('geometry', 'no_cka', 'unscaled', 'cka_only')


def project(values, width, pca_width):
    raw = torch.from_numpy(values)
    fitted = fit_transform(raw, pca_width)
    return fitted, transform(raw, fitted)[:, :width].numpy()


def clean_variance(reference, query, label, detector, batch_size):
    model = Bank.fit(reference, detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)
    errors = []
    for left in range(0, len(label), batch_size):
        span = slice(left, left + batch_size)
        cls = torch.as_tensor(label[span])
        x = torch.as_tensor(query[span], dtype=torch.float64)
        _, weights = model.min_score(*model.coefficients(x, cls), cls)
        fitted = (weights[:, None] @ model.references[cls]).squeeze(1)
        errors.append((x - fitted).square().mean(1).numpy())
    residual = np.concatenate(errors)
    if set(label) != set(range(len(reference))):
        raise ValueError('Clean scale fitting requires non-reference images for every class')
    return np.array([np.median(residual[label == i]) for i in range(len(reference))])


def parallel_trace(a, b, relative_floor):
    """Trace of A - A(A+B)^+ A, averaged across the entries' reference dimension."""
    eigen, basis = np.linalg.eigh(a + b)
    inverse = np.divide(1., eigen, out=np.zeros_like(eigen), where=eigen > eigen[:, -1:] * relative_floor)
    coordinates = np.swapaxes(basis, 1, 2) @ a
    loss = np.einsum('cij,ci->c', coordinates ** 2, inverse)
    return np.maximum(np.trace(a, axis1=1, axis2=2) - loss, 0.) / (a.shape[-1] - 1)


def select(run, config, model):
    previous = resolve_path(config['global_benchmark']['source_run'])
    params = config['reference_geometry']
    metadata = previous / f'{model}_inputs.json'
    info = read_json(metadata)
    width = params['budget'] // 2
    layers = [key for key in info['blocks'] if info['widths'][key] >= width]
    if len(layers) < 2:
        raise ValueError(f'Fewer than two usable layers for {model}')
    reps, gram, adjusted, noise = {}, {}, {}, {}
    with np.load(previous / f'{model}_features.npz', allow_pickle=False) as data:
        refs, y = data['refs'], data['train_y']
        independent = np.setdiff1d(np.arange(len(y)), refs.ravel())
        for name in layers:
            _, clean = project(data[f'train__{name}'], width, max(config['selection_rules']['budgets']))
            ref = clean[refs].astype(np.float64)
            scale = clean_variance(ref, clean[independent], y[independent], config['detector'],
                                   config['solver_batch_size'])
            noise[name] = scale.tolist()
            reps[name] = clean[independent]
            center = ref - ref.mean(axis=1, keepdims=True)
            gram[name] = (center @ center.swapaxes(1, 2)) / width
            adjusted[name] = gram[name] / np.maximum(scale, params['variance_floor'])[:, None, None]
    pairs = []
    for a, b in combinations(layers, 2):
        shared = parallel_trace(adjusted[a], adjusted[b], params['eigen_relative_floor'])
        unscaled = parallel_trace(gram[a], gram[b], params['eigen_relative_floor'])
        cka = normalized_cka(reps[a], reps[b])
        pairs.append(dict(layers=sorted((a, b)), geometry=float(shared.mean() * (1 - cka)),
                          no_cka=float(shared.mean()), unscaled=float(unscaled.mean()),
                          cka_only=1 - cka, cka=cka, shared_by_class=shared.tolist()))
    selected = {key: max(range(len(pairs)), key=lambda i: pairs[i][key]) for key in VARIANTS}
    path = run / f'{model}_geometry_lock.json'
    save_json(path, dict(pairs=pairs, selected=selected, noise=noise, normal_scale_n=len(independent),
                         source_metadata_sha256=sha256_file(metadata)))
    print(f'{model}: {len(pairs)} pairs, geometry selected {pairs[selected["geometry"]]["layers"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    config = load_config(args.config)
    config['run_models'] = list(config['baseline_runs'])
    budget = config['reference_geometry']['budget']
    if budget % 2 or budget not in config['selection_rules']['budgets']:
        raise ValueError('The geometry and archived two-layer controls must share an even budget')
    run = create_run(config, 'mstar-csrd-reference-geometry')
    print(f'RUN_DIR={run}', flush=True)
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        for model in config['run_models']:
            select(run, config, model)
    locks = {m: sha256_file(run / f'{m}_geometry_lock.json') for m in config['run_models']}
    finish_run(run, 'geometry_locked', geometry_lock_sha256=locks)


if __name__ == '__main__':
    main()
