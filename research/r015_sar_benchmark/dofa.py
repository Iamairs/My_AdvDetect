"""DoFA paper reconstruction for MSTAR, with explicitly bounded NSGA-II search.

Preserves block LOO, per-neuron IQR, logistic regression, and two-objective
NSGA-II. Last ResNet stage tensors replace the source paper's model interface.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from advdetect.detectors.baselines.sar import fit_linear, linear_score


def scan_regions(height, width, block, stride, padding):
    def starts(size):
        count = math.ceil((size - block) / stride) + 1 if padding else math.floor((size - block) / stride) + 1
        return [i * stride for i in range(max(count, 1))]
    return [(y, min(y + block, height), x, min(x + block, width))
            for y in starts(height) for x in starts(width) if y < height and x < width]


class DoFADetector(nn.Module):
    def __init__(self, model, config, scan=None):
        super().__init__()
        self.model, self.config = model, config
        self.scan = list(scan) if scan is not None else None
        self.history = []

    def vector(self, images, scan=None):
        block, stride, padding, layers = list(scan or self.scan)
        selected = self.config['stages'][-int(layers):]
        regions = scan_regions(*images.shape[-2:], block, stride, padding)
        if len(regions) < 4:
            raise ValueError('DoFA IQR requires at least four occlusion subsamples')
        size = int(self.config.get('scan_batch_size', 24))
        image_batch_size = int(self.config.get('image_batch_size', 1)) if not torch.is_grad_enabled() else 1
        outputs = []
        for batch in images.split(image_batch_size):
            chunks = []
            for start in range(0, len(regions), size):
                regions_chunk = regions[start:start + size]
                masks = images.new_ones(len(regions_chunk), 1, *images.shape[-2:])
                for row, (y0, y1, x0, x1) in enumerate(regions_chunk):
                    masks[row, :, y0:y1, x0:x1] = 0
                occluded = (batch[:, None] * masks[None]).flatten(0, 1)
                _, maps = self.model.forward_with_stages(occluded)
                values = torch.cat([maps[s - 1].flatten(1) for s in selected], 1)
                chunks.append(values.reshape(len(batch), len(regions_chunk), -1))
            response = torch.cat(chunks, 1)
            # LOO = original_feature - masked_feature. Its IQR equals the
            # masked-response IQR by translation/sign invariance, exactly.
            quartiles = torch.quantile(response, response.new_tensor([.25, .75]), dim=1)
            outputs.append(quartiles[1] - quartiles[0])
        return torch.cat(outputs)

    def forward(self, images):
        logits = self.model(images)
        vector = self.vector(images)
        return logits, linear_score(vector, self.mean, self.std, self.weight, self.bias)

    def fit_search(self, fit_images, fit_targets, selection_images, selection_targets, seed, device, logger=print):
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.operators.sampling.rnd import IntegerRandomSampling
        from pymoo.optimize import minimize
        from sklearn.metrics import roc_auc_score

        detector, cfg = self, self.config
        cache = {}
        def extract(images, scan):
            values = []
            with torch.no_grad():
                for start in range(0, len(images), 8):
                    values.append(detector.vector(images[start:start + 8].to(device), scan).cpu())
            return torch.cat(values).numpy()

        class Problem(ElementwiseProblem):
            def __init__(self):
                super().__init__(n_var=4, n_obj=2, n_ieq_constr=1,
                                 xl=[cfg['block_range'][0], cfg['stride_range'][0], 0, 1],
                                 xu=[cfg['block_range'][1], cfg['stride_range'][1], 1, len(cfg['stages'])], vtype=int)

            def _evaluate(self, candidate, out, *args, **kwargs):
                scan = tuple(int(v) for v in candidate)
                n = len(scan_regions(*fit_images.shape[-2:], *scan[:3]))
                if n > cfg['max_subsamples'] or n < 4:
                    out['F'], out['G'] = [float(n), 0.], [max(n - cfg['max_subsamples'], 4 - n)]
                    return
                if scan not in cache:
                    started = time.perf_counter()
                    values = extract(fit_images, scan)
                    params = fit_linear(values, fit_targets, seed, cfg['logistic_max_iter'])
                    validation = extract(selection_images, scan)
                    scores = linear_score(torch.from_numpy(validation), *params).numpy()
                    auc = float(roc_auc_score(selection_targets, scores))
                    cache[scan] = (auc, params)
                    record = {'scan': list(scan), 'subsamples': n, 'development_auroc': auc,
                              'feature_dimension': values.shape[1], 'seconds': time.perf_counter() - started}
                    detector.history.append(record)
                    logger('DoFA NSGA-II ' + str(record), flush=True)
                out['F'], out['G'] = [float(n), -cache[scan][0]], [0.]

        result = minimize(Problem(), NSGA2(pop_size=int(cfg['population']),
                          sampling=IntegerRandomSampling(),
                          crossover=SBX(prob=1., eta=15, vtype=float, repair=RoundingRepair()),
                          mutation=PM(prob=1., eta=20, vtype=float, repair=RoundingRepair()),
                          eliminate_duplicates=True), ('n_gen', int(cfg['generations'])), seed=int(seed), verbose=False)
        if result.X is None or not cache:
            raise RuntimeError('DoFA search found no feasible scan; change declared bounds, not test-driven fallback')
        front = np.atleast_2d(result.X)
        from .dofa_selection import select_front
        candidates=[{'scan':[int(v) for v in row],
                     'subsamples':len(scan_regions(*fit_images.shape[-2:], *[int(v) for v in row[:3]])),
                     'auroc':cache[tuple(int(v) for v in row)][0]} for row in front]
        chosen=tuple(select_front(candidates)['scan'])
        self.scan = list(chosen)
        self.mean, self.std, self.weight, self.bias = cache[chosen][1]
        self.front = [{'scan': list(row), 'auroc': cache[tuple(row)][0],
                       'subsamples': len(scan_regions(*fit_images.shape[-2:], *row[:3]))} for row in front.astype(int).tolist()]
        return {'selected_scan': self.scan, 'pareto_front': self.front, 'evaluations': self.history,
                'selection_rule': 'paper_two_members_max_AUROC_otherwise_Eq16; exactly_three_assumed_Eq16; no_test_data',
                'adaptation': 'MSTAR128_ResNet18_flattened_post_stage_features_reduced_search_budget'}
