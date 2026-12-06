"""Re-route samples whose restored model predictions differ from cached labels."""
from __future__ import annotations

import argparse

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from collect import (Bank, extra_features, fit_scores, fit_transform, load_config, prior_run,
                     read_json, resolve_path, save_json, transform)


def replay_model(run, config, model):
    metadata = read_json(run / f'{model}_layouts.json')
    mismatches = {k: v['prediction_differences'] for k, v in metadata['additional'].items()
                  if v['prediction_differences']}
    if not mismatches:
        return
    inputs = metadata['source_feature_inputs']
    prior = resolve_path(config['global_benchmark']['source_run'])
    detector = config['detector']
    with np.load(prior / f'{model}_features.npz', allow_pickle=False) as features:
        additional, frozen, replayed, identities = extra_features(config, model, inputs, features, list(mismatches))
        if {k: v['prediction_differences'] for k, v in identities.items()} != mismatches:
            raise ValueError(f'Additional prediction replay is unstable for {model}')
        refs = features['refs']
        masks = {k: replayed[k] != frozen[k] for k in mismatches}
        train, query = {}, {}
        for layer in dict.fromkeys(inputs['blocks'] + inputs['fixed']):
            data = torch.from_numpy(features[f'train__{layer}'])
            fitted = fit_transform(data, max(config['selection_rules']['budgets']))
            train[layer] = transform(data, fitted).numpy()
            query[layer] = {k: transform(additional[k][layer][masks[k]], fitted).numpy() for k in mismatches}
        size = np.cumsum(list(mismatches.values()))[:-1]
        classes = np.concatenate([replayed[k][masks[k]] for k in mismatches])
        values = {f'{k}_pred': v for k, v in replayed.items()}
        for budget, config_layout in metadata['budgets'].items():
            rescored = []
            for combo in config_layout['layouts']:
                width = int(budget) // len(combo)
                bank = np.concatenate([train[layer][refs, :width] for layer in combo], axis=2)
                points = np.concatenate([np.concatenate([query[layer][k][:, :width] for layer in combo], 1)
                                         for k in mismatches])
                fit = Bank.fit(bank, detector['eta'], detector['gap_limit'], prior_run.CertifiedSimplexQP)
                result, _ = fit_scores(fit, points, classes, width, config['solver_batch_size'], rescore=False)
                rescored.append(result['value'])
            for k, scores in zip(mismatches, np.split(np.stack(rescored), size, axis=1), strict=True):
                values[f'{budget}_{k}'] = scores
    np.savez_compressed(run / f'{model}_replay.npz', **values)
    save_json(run / f'{model}_replay.json', identities)
    print(f'{model}: re-routed {mismatches}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    threads = config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        for model in config['run_models']:
            replay_model(run, config, model)


if __name__ == '__main__':
    main()
