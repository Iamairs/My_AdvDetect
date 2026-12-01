"""仅核对编码接受集合与部分可靠位条件；不加载图像或训练神经网络。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from advdetect.utils.artifacts import create_run, finish_run, save_json
from advdetect.utils.config import load_config


def hadamard(order):
    if order < 2 or order & (order - 1):
        raise ValueError('Hadamard order must be a power of two >= 2')
    h = np.array([[1]], dtype=np.int8)
    while len(h) < order:
        h = np.block([[h, h], [h, -h]])
    return h


def support(logits, code, k):
    aligned = logits[:, None, :] * code[None, :, :]
    return np.sort(aligned, axis=-1)[..., k]


def run(config, directory):
    cfg, check = config['code'], config['check']
    c = hadamard(int(cfg['hadamard_order']))[:int(cfg['num_classes'])]
    if cfg['remove_constant_column']:
        c = c[:, 1:]
    n, m = c.shape
    k, gamma = int(cfg['allowed_failures']), float(cfg['acceptance_margin'])
    if n < 2 or m > 20 or not 0 < gamma < 1 or not 0 <= k < m:
        raise ValueError('Invalid or oversized exhaustive-check setting')
    distances = (c[:, None, :] != c[None, :, :]).sum(-1)
    dmin = int(distances[~np.eye(n, dtype=bool)].min())
    if 2 * k >= dmin:
        raise ValueError('Acceptance sets need disjoint error budgets')
    masks = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1).astype(np.int16)
    binary_outputs = 2 * masks - 1
    all_support = support(binary_outputs, c, k)
    accepted = all_support >= gamma
    assert (accepted.sum(1) <= 1).all()
    hamming = (binary_outputs[:, None, :] != c[None, :, :]).sum(-1)
    assert np.array_equal(accepted, hamming <= k)
    per_class, examples = [], []
    ys = range(n) if check['enumerate_all_classes'] else [0]
    for y in ys:
        wrong = [t for t in range(n) if t != y]
        disagreement = (c[wrong] != c[y]).astype(np.int16)
        fixed_opposition = masks @ disagreement.T
        certificate = (fixed_opposition > k).all(1)
        # For the abstract box of free bits this condition is exact:
        # if it fails, choosing the target code on every free bit constructs
        # an admissible wrong accepted output. Real NN outputs need not fill this box.
        unsafe_masks = masks[~certificate].astype(bool)
        targets = np.asarray(wrong)[fixed_opposition[~certificate].argmin(1)]
        witness = np.where(unsafe_masks, c[y][None, :], c[targets])
        witness_support = support(witness, c, k)
        assert (witness_support[np.arange(len(targets)), targets] >= gamma).all()
        assert (witness_support.argmax(1) != y).all()
        counts = masks.sum(1)
        min_fixed = int(counts[certificate].min())
        chosen = np.flatnonzero(certificate & (counts == min_fixed))[0]
        p = masks[chosen].astype(bool)
        free = np.flatnonzero(~p)
        combinations = ((np.arange(1 << len(free))[:, None] >> np.arange(len(free))) & 1)
        outputs = np.tile(c[y], (len(combinations), 1))
        outputs[:, free] = 2 * combinations - 1
        scores = support(outputs, c, k)
        assert not ((scores.argmax(1) != y) & (scores.max(1) >= gamma)).any()
        # Interval proof: fixed signed margins are 1; free ones may be anywhere
        # in [-M, M]. The (k+1)-th largest opposing lower bound must exceed -gamma.
        lower = np.where(p, 1.0, -float(check['unsafe_interval_magnitude']))
        blocker = min(np.sort(lower[j.astype(bool)])[-(k + 1)] for j in disagreement)
        assert blocker + gamma > 0
        target = wrong[int(fixed_opposition[chosen].argmin())]
        candidate = c[y].astype(float)
        candidate[free] = float(check['example_target_magnitude']) * c[target, free]
        assert np.abs(candidate).max() <= float(check['unsafe_interval_magnitude'])
        candidate_support = support(candidate[None], c, k)[0]
        if y == 0:
            assert candidate_support.argmax() != y and candidate_support.max() < gamma
        per_class.append({'class': y, 'certifying_masks': int(certificate.sum()),
                          'total_masks': len(masks), 'minimum_fixed_bits': min_fixed,
                          'fixed_indices': np.flatnonzero(p).tolist(),
                          'opposition_counts': fixed_opposition[chosen].tolist(),
                          'enumerated_free_assignments': len(outputs)})
        examples.append({'class': y, 'target': target, 'logits': candidate.tolist(),
                         'class_support': candidate_support.tolist(),
                         'prediction': int(candidate_support.argmax()),
                         'accepted': bool(candidate_support.max() >= gamma)})
    # Negative control: a bare codebook never prevents the network from emitting
    # an entire wrong valid codeword.
    wrong_valid = c[1].astype(float)[None]
    negative = support(wrong_valid, c, k)[0]
    assert negative.argmax() == 1 and negative.max() >= gamma
    result = {'status': 'passed', 'scope': 'finite combinatorial check, not image robustness',
              'code_shape': [n, m], 'minimum_hamming_distance': dmin,
              'allowed_failures': k, 'gamma': gamma,
              'binary_output_states': len(binary_outputs), 'per_class': per_class,
              'examples': examples,
              'negative_control_wrong_valid_code_is_accepted': True,
              'network_bounds_computed': False, 'image_training_or_attack_run': False}
    save_json(directory / 'geometry.json', result)
    save_json(directory / 'codebook.json', c.tolist())
    (directory / 'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    finish_run(directory, 'complete', scope=result['scope'])
    print({'run': str(directory), 'status': result['status'],
           'code_shape': result['code_shape'], 'dmin': dmin,
           'minimum_fixed_bits_per_class': [r['minimum_fixed_bits'] for r in per_class],
           'class0_example': examples[0]}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiments/methods/verified_code_evidence/p0_code_geometry.yaml')
    config = load_config(parser.parse_args().config)
    directory = create_run(config, 'p0-code-geometry')
    try:
        run(config, directory)
    except Exception as exc:
        finish_run(directory, 'failed', error=repr(exc))
        raise
