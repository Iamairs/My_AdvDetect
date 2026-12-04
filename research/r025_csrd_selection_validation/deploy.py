"""Normal-only setup for the optional automatic CSRD ensemble and scale guard."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ensemble import partition_calibration, scale_parameters
from equal_budget import prior_run
from geometry import pack, select
from screening import Bank, evaluate
from shape_guard import feature_grids, guarded_blocks


@dataclass
class SelectedDetector:
    model: object
    hooks: list
    points: list
    transforms: list
    configurations: list
    banks: list
    transform: object
    device: object
    threshold: float | None = None
    center: np.ndarray | None = None
    scale: np.ndarray | None = None

    def embed(self, batches):
        logits, raw = prior_run.capture(self.model, self.hooks, batches, self.device)
        labeled = logits.argmax(axis=1)
        maps = {i: self.transform(x, p).numpy() for i, x, p in zip(self.points, raw, self.transforms, strict=True)}
        return labeled, [pack(maps, combo, widths) for combo, widths in self.configurations]

    def branch_scores(self, labels, packed):
        result = []
        labels = torch.as_tensor(labels, dtype=torch.int64)
        with threadpool_limits(limits=2):
            for bank, query in zip(self.banks, packed, strict=True):
                rows = []
                for left in range(0, len(labels), 512):
                    part = slice(left, left + 512)
                    args = bank.coefficients(query[part], labels[part])
                    raw, _ = bank.min_score(*args, labels[part])
                    rows.append(raw.numpy())
                result.append(np.concatenate(rows, axis=0))
        return np.stack(result)

    def calibrate(self, batches, groups, target_fpr, seed):
        labels, packed = self.embed(batches)
        scores = self.branch_scores(labels, packed)
        if scores.shape[1] != len(groups):
            raise ValueError('Calibration grouping and sample count differ')
        if len(self.banks) == 1:
            control = scores[0]
        else:
            normal, holdout = partition_calibration(groups, seed)
            self.center, self.scale = scale_parameters(scores[:, None], normal)
            control = self.normalized(scores)[holdout]
        position = int(np.ceil((len(control) + 1) * (1 - target_fpr))) - 1
        self.threshold = float(np.sort(control)[position]) if position < len(control) else float('inf')

    def normalized(self, branches):
        if self.center is None:
            return branches[0]
        return ((np.log(np.maximum(branches, 1e-12)) - self.center[:, None]) / self.scale[:, None]).max(axis=0)

    def score(self, batches):
        labels, coordinates = self.embed(batches)
        return labels, self.normalized(self.branch_scores(labels, coordinates))

    def predict(self, batches, *, use_certificate=True):
        if self.threshold is None:
            raise ValueError('Fit a normal calibration threshold before prediction')
        labels, packed = self.embed(batches)
        if len(self.banks) == 1 or not use_certificate:
            score = self.normalized(self.branch_scores(labels, packed))
            return labels, score > self.threshold
        with threadpool_limits(limits=2):
            cuts = np.exp(self.center + self.scale * self.threshold)
            flags, _ = evaluate(*self.banks, *packed, labels, cuts)
        return labels, flags


def fit_guarded(model, example, nclasses, reference, reference_labels, selection, selection_labels, selection_groups,
                calibration, calibration_groups, configuration, device, *, apply_scale_guard=True,
                reference_ids=None):
    """Fit a detector from disjoint normal splits. Iterators are in the provided label order."""
    from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform

    cfg = configuration['detector']
    geom = configuration['geometry']
    model = model.to(device).eval()
    example = example.to(device)
    points = prior_run.discover(model, example, nclasses)
    _, raw_train = prior_run.capture(model, points, reference, device)
    keep, duplicates = prior_run.unique_representations(points, raw_train)
    points, raw_train = [points[i] for i in keep], [raw_train[i] for i in keep]
    logits, raw_select = prior_run.capture(model, points, selection, device)
    study = configuration['study']
    width = study['width']
    reference_labels = np.asarray(reference_labels)
    if not np.array_equal(np.unique(reference_labels), np.arange(nclasses)):
        raise ValueError('The reference set needs coverage of every classifier class')
    with threadpool_limits(limits=2):
        fitted = [fit_transform(x, width) for x in raw_train]
        train, dev = [[transform(x, p).numpy() for x, p in zip(data, fitted, strict=True)]
                      for data in (raw_train, raw_select)]
        refs = (prior_run.normal_references(train, reference_labels, cfg, choose_medoids)
                if reference_ids is None else np.asarray(reference_ids, dtype=np.int64))
        if (refs.shape != (nclasses, cfg['reference_count']) or (refs < 0).any()
                or (refs >= len(reference_labels)).any()
                or not np.all(reference_labels[refs] == np.arange(nclasses)[:, None])):
            raise ValueError('Reference identities do not match the classes and configured count')
        roles, trials, pools, _ = select(raw_train, reference_labels, train, dev, refs, logits,
                                        np.asarray(selection_labels), np.asarray(selection_groups), cfg, study, geom,
                                        prior_run.qp_score, prior_run.CertifiedSimplexQP)
        branch_names = ('global_balanced', 'uniform_anchor')
        layouts = [roles[name] for name in branch_names]
        sizes = feature_grids(model, [p.path for p in points], example)
        proposed = guarded_blocks(sizes, layouts) if apply_scale_guard else None
        if proposed:
            count, remainder = divmod(width, len(proposed))
            budget = [count + int(i < remainder) for i in range(len(proposed))]
            if all(train[i].shape[1] >= d for i, d in zip(proposed, budget, strict=True)):
                layouts = [(proposed, budget)]
            else:
                proposed = None
        layouts = list(dict.fromkeys((tuple(combo), tuple(dims)) for combo, dims in layouts))
        used = sorted({i for combo, _ in layouts for i in combo})
        slots = [Bank.fit(pack([x[refs] for x in train], combo, dims), cfg['eta'], cfg['gap_limit'],
                          prior_run.CertifiedSimplexQP) for combo, dims in layouts]
    node = SelectedDetector(model, [points[i] for i in used], used, [fitted[i] for i in used], layouts, slots, transform, device)
    node.calibrate(calibration, calibration_groups, cfg['target_fpr'], configuration['calibration_seed'])
    proof = dict(layouts=[[[points[i].path for i in combo], list(dims)] for combo, dims in layouts],
                 branches={name: [[points[i].path for i in roles[name][0]], roles[name][1]] for name in branch_names},
                 candidate_pools=[dict(pool, paths=[points[i - 1].path for i in pool['candidates']]) for pool in pools],
                 normal_trials=trials,
                 traced_grids=dict(zip((p.path for p in points), sizes, strict=True)),
                 duplicates=duplicates, scale_guard_triggered=bool(proposed))
    return node, proof
