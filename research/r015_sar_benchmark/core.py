"""Frozen comparison protocol, shared-reference adaptation, and paired metrics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import Subset

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.optimization.simplex import simplex_value, FixedSimplexQP
from advdetect.utils.artifacts import sha256_file, stable_hash
from advdetect.utils.config import resolve_path
from research.r002_shared_reference import SharedReferenceDetector


def stratified_take(labels, count, seed):
    labels = np.asarray(labels)
    if count <= 0 or count >= len(labels):
        return np.arange(len(labels)).tolist()
    rng = np.random.default_rng(seed)
    allocation = np.bincount(labels) * count / len(labels)
    take = np.floor(allocation).astype(int)
    for c in np.argsort(-(allocation - take), kind='stable')[:count - take.sum()]:
        take[c] += 1
    return sorted(i for c, n in enumerate(take) for i in rng.permutation(np.flatnonzero(labels == c))[:n].tolist())


def load_data(config):
    cfg = config['dataset']
    root = resolve_path(cfg['root'])
    sources = {name: MstarImages(root / name) for name in ('train', 'val', 'test')}
    if not sources['train'].classes == sources['val'].classes == sources['test'].classes:
        raise ValueError('MSTAR class order mismatch')
    # Match historical per-class rounding/order, not a newly randomized split.
    labels = np.asarray(sources['val'].targets)
    rng = np.random.default_rng(int(cfg['split_seed']))
    ideal = np.bincount(labels) * cfg['calibration_size'] / len(labels)
    allocation = np.floor(ideal).astype(int)
    for c in np.argsort(-(ideal - allocation), kind='stable')[:cfg['calibration_size'] - allocation.sum()]:
        allocation[c] += 1
    calibration, development = [], []
    for c, count in enumerate(allocation):
        indices = rng.permutation(np.flatnonzero(labels == c))
        calibration.extend(indices[:count].tolist())
        development.extend(indices[count:].tolist())
    rng.shuffle(calibration)
    rng.shuffle(development)
    target = json.loads(resolve_path(cfg['target_partition']).read_text(encoding='utf-8'))
    target_calibration, evaluation = target['calibration_ids'], target['evaluation_ids']
    if set(target_calibration) & set(evaluation) or set(target_calibration + evaluation) != set(range(len(sources['test']))):
        raise ValueError('Target calibration and evaluation must partition official test without overlap')
    limit = int(config['evaluation'].get('limit', 0))
    if limit:
        positions = stratified_take([sources['test'].targets[i] for i in evaluation], limit, int(cfg['split_seed']))
        evaluation = [evaluation[i] for i in positions]
    selection = stratified_take([sources['val'].targets[i] for i in development], int(config['selection_size']), int(cfg['split_seed']) + 1)
    supervised_fit = stratified_take(sources['train'].targets, int(config['supervised_fit_size']), int(cfg['split_seed']) + 2)
    ids = {'fit': list(range(len(sources['train']))), 'supervised_fit': supervised_fit,
           'development': [development[i] for i in selection], 'source_calibration': calibration,
           'target_calibration': target_calibration, 'evaluation': evaluation}
    data = {key: Subset(sources['train' if key in ('fit', 'supervised_fit') else
                                    'val' if key in ('development', 'source_calibration') else 'test'], index)
            for key, index in ids.items()}
    manifest = {'classes': sources['train'].classes, 'ids': ids, 'counts': {k: len(v) for k, v in ids.items()},
                'source_split_seed': cfg['split_seed'], 'roles': {'supervised_fit': 'subset_of_normal_fit',
                'target_calibration': 'normal_15degree_only; never detector selection',
                'evaluation': 'disjoint_15degree_subset; previously_inspected_in_older_studies'},
                'classifier_selection_overlap': '17degree val used for original classifier epoch selection',
                'scope': config['evaluation']['scope']}
    return data, sources, manifest


def stack_data(dataset):
    rows = [dataset[i] for i in range(len(dataset))]
    return torch.stack([r[0] for r in rows]), torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows])


def audit_sources(config, sources, manifest):
    content, entries = {}, {}
    for split, dataset in sources.items():
        entries[split] = []
        for path, label in dataset.dataset.samples:
            digest = sha256_file(Path(path))
            content.setdefault(digest, []).append((split, Path(path).name))
            entries[split].append([str(Path(path).relative_to(resolve_path(config['dataset']['root']))), label, digest])
    cross = [items for items in content.values() if len({r[0] for r in items}) > 1]
    if cross:
        raise ValueError('Duplicate image content across source splits: ' + str(cross[:3]))
    root = resolve_path(config['dataset']['root'])
    converted = json.loads((root / 'conversion_manifest.json').read_text(encoding='utf-8'))
    # All PNG source identities are checked; sampled binary-to-PNG equality is
    # checked separately by the runner, with no assumptions about second plane.
    if len(converted['records']) != sum(len(v) for v in sources.values()):
        raise ValueError('Converted manifest count mismatch')
    if converted.get('format_version', 1) >= 2:
        expected = {r['output']: r['png_sha256'] for r in converted['records']}
        for split_entries in entries.values():
            for relative, _, digest in split_entries:
                if expected.get(relative) != digest:
                    raise ValueError('MSTAR v2 PNG bytes differ from conversion manifest: ' + relative)
    return {'split_content_sha256': {k: stable_hash(v) for k, v in entries.items()},
            'cross_split_duplicate_count': len(cross), 'data_manifest_sha256': stable_hash(manifest),
            'conversion_manifest_sha256': sha256_file(root / 'conversion_manifest.json'),
            'raw_root': str(resolve_path(config['dataset']['raw_root'])),
            'source_depression': '17degree train/val;15degree official test'}


def load_model(config, device):
    path = resolve_path(config['model']['checkpoint'])
    payload = torch.load(path, map_location='cpu', weights_only=False)
    validate_classifier_dataset(payload, resolve_path(config['dataset']['root']))
    model = MstarResNet18(payload).to(device).eval().requires_grad_(False)
    return model, {'path': str(path), 'sha256': sha256_file(path),
                   'normalization_mean': payload['normalization_mean'], 'normalization_std': payload['normalization_std'],
                   'classes': payload['class_names'], 'best_epoch': payload['best_epoch']}


class CSRDAdapter(nn.Module):
    def __init__(self, model, shared_config, device):
        super().__init__()
        self.model, self.config = model, shared_config
        self.detector = SharedReferenceDetector(model, shared_config, device)
        self.final = True
        self.last_gap = None
        self.last_iterations = None
        self.lipschitz = {}
        self.qp_backend = None

    def __getstate__(self):
        state = super().__getstate__().copy()
        state['qp_backend'] = None  # OSQP workspaces are rebuilt, never pickled.
        return state

    def fit(self, data, full_config):
        # The existing feature collector reads full_config['shared']; synchronize
        # it with this candidate so grid=2 is fitted and scored identically.
        candidate_config = {**full_config, 'shared': self.config}
        return self.detector.fit(data, candidate_config)

    def details(self, images):
        logits, z = self.detector.features(images)
        classes = logits.argmax(1).detach()
        gram, linear, constant = self.detector.objective(z, classes, return_terms=True)
        if not self.lipschitz:
            key = next(iter(self.detector._grams))
            all_gram = self.detector._grams[key][0]
            self.lipschitz['all'] = 2 * torch.linalg.eigvalsh(all_gram).amax(-1).clamp_min(1e-12)
        steps = int(self.config['final_solver_steps'] if self.final else self.config['adaptive_solver_steps'])
        if self.config.get('solver_backend','osqp') == 'osqp':
            if getattr(self,'qp_backend',None) is None:
                key = next(iter(self.detector._grams))
                self.qp_backend = FixedSimplexQP(self.detector._grams[key][0])
            value,w,gap,iterations = self.qp_backend.value(gram,linear,constant,classes)
        else:
            value, w, gap, iterations = simplex_value(gram, linear, constant, steps,
                                                    float(self.config.get('gap_tolerance', 1e-5)), self.lipschitz['all'][classes])
        self.last_gap, self.last_iterations = gap.detach(), iterations
        if self.final and float(gap.max()) > float(self.config.get('gap_tolerance', 1e-5)):
            value, w, gap, iterations = simplex_value(gram, linear, constant, max(5000, 2 * steps),
                                                    float(self.config.get('gap_tolerance', 1e-5)), self.lipschitz['all'][classes])
            self.last_gap, self.last_iterations = gap.detach(), iterations
            if float(gap.max()) > float(self.config.get('gap_tolerance', 1e-5)):
                raise RuntimeError(f'CSRD QP final convergence failure: gap={float(gap.max())}')
        residuals = []
        for bank, target in zip(self.detector.banks['shared'], z):
            reconstruction = torch.bmm(w[:, None], bank.to(w)[classes]).squeeze(1)
            residuals.append((target - reconstruction).square().mean(1))
        return logits, value, torch.stack(residuals, 1), w, gap

    def forward(self, x):
        logits, values, _, _, _ = self.details(x)
        return logits, values


def empirical_tpr(clean, adversarial, target=.05):
    if not len(clean) or not len(adversarial):
        return None
    fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(clean)), np.ones(len(adversarial))], np.r_[clean, adversarial])
    return float(tpr[fpr <= target + 1e-12].max())


def paired_metrics(clean, adv, labels, clean_logits, adv_logits, threshold, target_fpr=.05):
    clean, adv = np.asarray(clean), np.asarray(adv)
    labels, cp, ap = np.asarray(labels), np.asarray(clean_logits).argmax(1), np.asarray(adv_logits).argmax(1)
    if not (np.isfinite(clean).all() and np.isfinite(adv).all()):
        raise ValueError('Detection scores contain nonfinite values')
    correct = cp == labels
    success = correct & (ap != labels)
    def auc(a, b):
        return float(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])) if len(a) and len(b) else None
    def mean(v):
        return float(np.mean(v)) if len(v) else None
    return {'n': len(labels), 'clean_correct_n': int(correct.sum()), 'successful_attack_n': int(success.sum()),
            'clean_accuracy': mean(correct), 'adversarial_accuracy': mean(ap == labels),
            'asr_clean_correct': mean((ap != labels)[correct]), 'auroc_all': auc(clean, adv),
            'auroc_clean_correct_vs_successful': auc(clean[correct], adv[success]),
            'tpr_at_empirical_fpr5_all': empirical_tpr(clean, adv, target_fpr),
            'tpr_at_empirical_fpr5_successful': empirical_tpr(clean[correct], adv[success], target_fpr),
            'fixed_threshold': float(threshold), 'clean_fpr_all': mean(clean > threshold),
            'clean_fpr_correct': mean(clean[correct] > threshold), 'tpr_all': mean(adv > threshold),
            'tpr_successful': mean(adv[success] > threshold),
            'joint_bypass_clean_correct': mean(((ap != labels) & (adv <= threshold))[correct]),
            'bypass_given_success': mean((adv[success] <= threshold))}
