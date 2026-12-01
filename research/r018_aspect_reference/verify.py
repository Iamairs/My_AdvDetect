"""Independently replay selected published scores and draw the normal-pair diagnostic."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
from PIL import Image
from scipy.optimize import minimize
import torch

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r018_aspect_reference.study import features, load_json


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def reference_indices(query, distances, pool, k):
    # Python sort deliberately avoids the vectorized implementation under check.
    return sorted(pool, key=lambda j: (distances(query, j), j))[:k]


def angle_distance(a, b):
    difference = abs(a % 360 - b % 360)
    return min(difference, 360 - difference)


def verify(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cfg = load_config(out / 'config.yaml')
    torch.set_num_threads(cfg['cpu_threads'])
    root = resolve_path(cfg['dataset_root'])
    checkpoint = resolve_path(cfg['checkpoint'])
    binding = load_json(out / 'input_binding.json')
    assert binding['weight_sha256'] == sha256_file(checkpoint)
    assert binding['conversion_manifest_sha256'] == sha256_file(root / 'conversion_manifest.json')
    partition = load_json(out / 'split_manifest.json')
    summary = load_json(out / 'summary.json')
    assert load_json(out / 'metadata.json')['status'] == 'complete'
    fit = csv_rows(out / 'fit_reference_pool.csv')
    fit_state = torch.load(out / 'fit_state.pt', map_location='cpu', weights_only=True)
    data = {s: csv_rows(out / f'{s}_clean_scores.csv') for s in ['val', 'test']}
    for split in data:
        cal, test = (partition[split][k] for k in ['calibration', 'evaluation'])
        assert set(cal).isdisjoint(test) and sorted(cal + test) == list(range(len(data[split])))
        assert {data[split][i]['scene'] for i in cal}.isdisjoint(data[split][i]['scene'] for i in test)
        if split == 'test':
            assert {data[split][i]['scene'] for i in cal}.isdisjoint(data[split][i]['scene'] for i in partition['cache_ids'])
    model_payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_classifier_dataset(model_payload, root)
    device = choose_device(binding['device'])
    model = MstarResNet18(model_payload).to(device).eval()
    rng = np.random.default_rng(cfg['seed'] + 617)
    max_error, qp_checks, selection_checks = 0.0, 0, 0
    for split, rows in data.items():
        with np.load(out / f'{split}_clean_references.npz') as memberships:
            selected = sorted(rng.choice(partition[split]['evaluation'], size=8, replace=False).tolist())
            dataset = MstarImages(root / split)
            batch_size = cfg['batch_size']
            batches = {}
            for i in selected:
                start = i // batch_size * batch_size
                if start not in batches:
                    xs = torch.stack([dataset[j][0] for j in range(start, min(start + batch_size, len(dataset)))])
                    batches[start] = features(model, [xs], cfg, device)
            for i in selected:
                feats, preds = batches[i // batch_size * batch_size]
                index = i % batch_size
                record = rows[i]
                assert preds[index] == int(record['pred'])
                z = np.stack([((x[index] - t['mean']) @ t['components'] / t['std']).numpy()
                              for x, t in zip(feats, fit_state['transforms'])]).astype(float)
                pool = [j for j, ref in enumerate(fit) if ref['label'] == record['pred'] and ref['parent_scene'] != record['scene']]
                for key in ['A_global64', 'B_global16', 'C_angle16', 'D_shuffle00']:
                    used = memberships[key][i].tolist()
                    assert set(used).issubset(pool) and len(set(used)) == len(used)
                    if key == 'C_angle16':
                        expected = reference_indices(float(record['angle']), lambda az, j: angle_distance(az, float(fit[j]['angle'])), pool, cfg['matched_k'])
                        assert used == expected
                        selection_checks += 1
                    if key == 'D_shuffle00':
                        shuffled = fit_state['angles_permuted'][0].numpy()
                        expected = reference_indices(float(record['angle']), lambda az, j: angle_distance(az, shuffled[j]), pool, cfg['matched_k'])
                        assert used == expected
                        selection_checks += 1
                    refs = fit_state['features'][used].numpy().transpose(1, 2, 0)
                    k = len(used)

                    def residual(w):
                        return (refs @ w - z)

                    def loss(w):
                        return np.square(residual(w)).mean() + cfg['eta'] * (w @ w)

                    solved = minimize(loss, np.full(k, 1 / k), method='SLSQP', bounds=[(0.0, 1.0)] * k,
                                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1, 'jac': lambda w: np.ones(k)},
                                      jac=lambda w: 2 * (refs.reshape(-1, k).T @ residual(w).reshape(-1) / z.size + cfg['eta'] * w),
                                      options={'ftol': 1e-12, 'maxiter': 1000})
                    if not solved.success:
                        raise ValueError(f'Independent SLSQP failed: {solved.message}')
                    error = abs(float(record[key]) - solved.fun)
                    if error > 3e-5:
                        raise ValueError(f'Independent score mismatch for {split}/{i}/{key}: {error}')
                    max_error = max(max_error, error)
                    qp_checks += 1
    pairing = [r for r in data['val'] if r['label'] == r['pred']]
    near, far = (np.array([float(r[k]) for r in pairing]) for k in ['C_angle16', 'diagnostic_far90'])
    assert len(pairing) == summary['normal_mechanism']['val_clean_correct_n']
    assert int((near < far).sum()) == summary['normal_mechanism']['near_beats_far_n']
    delta = far - near
    # Show the image pair nearest to the median effect, rather than an extreme pair.
    example = pairing[int(np.argmin(np.abs(delta - np.median(delta))))]
    i = int(example['test_id'])
    with np.load(out / 'val_clean_references.npz') as refs:
        near_ex = fit[refs['C_angle16'][i, 0]]
        far_ex = fit[refs['diagnostic_far90'][i, 0]]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1), gridspec_kw={'width_ratios': [1, 1, 1, 1.7]})
    for ax, record, title in zip(axes[:3], [example, near_ex, far_ex], ['Query', 'Nearest reference', 'Reference near +90°']):
        with Image.open(root / (record.get('path') or record['output'])) as img:
            ax.imshow(np.asarray(img), cmap='gray', vmin=0, vmax=255)
        ax.set_title(f'{title}\n{float(record["angle"]):.1f}°', fontsize=10)
        ax.axis('off')
    ax = axes[3]
    maximum = max(near.max(), far.max())
    ax.scatter(near, far, alpha=.38, s=12, color='#2a7893')
    ax.plot([0, maximum], [0, maximum], color='.4', ls=':')
    ax.set(xlabel='Near-aspect CSRD score', ylabel='Far-aspect CSRD score', title='All correct 17° validation images')
    ax.grid(alpha=.12)
    fig.tight_layout()
    fig.savefig(out / 'normal_angle_pairs.png', dpi=180, facecolor='white')
    plt.close(fig)
    result = {'status': 'passed', 'scene_splits_checked': 2, 'feature_replay_device': str(device),
              'score_replays_using_scipy_slsqp_in_place_of_osqp': qp_checks,
              'manual_selection_checks': selection_checks, 'max_abs_score_difference': max_error,
              'figure_example': {'query': example['path'], 'nearest': near_ex['output'], 'far': far_ex['output'],
                                 'near_score': float(example['C_angle16']), 'far_score': float(example['diagnostic_far90'])},
              'verification_script_sha256': sha256_file(Path(__file__))}
    save_json(out / 'independent_verification.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    verify(resolve_path(parser.parse_args().run))
