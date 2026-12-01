"""Official LR MLP/slicing with generic ResNet18 targets and auditable attacks."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from advdetect.detectors.baselines.lr import upstream


class FeatureExtractor:
    def __init__(self, model, layer_names, dataset_name):
        self.model, self.layer_names, self.dataset_name = model, list(layer_names), dataset_name
        self.modules = dict(model.named_modules())
        if any(name not in self.modules for name in self.layer_names):
            raise ValueError('Unknown selected module')

    def __call__(self, images):
        captured, handles = {}, []
        def hook(name):
            def capture(module, inputs, output):
                captured[name] = output
            return capture
        try:
            for name in self.layer_names:
                handles.append(self.modules[name].register_forward_hook(hook(name)))
            if self.dataset_name == 'mstar_soc':
                logits, maps = self.model.forward_with_stages(images)
                target = self.model.backbone.avgpool(maps[-1]).flatten(1)
            else:
                logits, maps = self.model.forward_features(images)
                backbone = getattr(self.model, 'backbone', self.model)
                target = backbone.pool(maps[-1]).flatten(1)
            vectors = {}
            for name in self.layer_names:
                value = captured[name].flatten(1)
                vectors[name] = value[:, int(value.shape[1] * .2):int(value.shape[1] * .8)]
            return logits, target, vectors
        finally:
            for handle in handles:
                handle.remove()


class SweepLR(nn.Module):
    def __init__(self, model, layer_names, dataset_name, input_dim, hidden_dim=2048):
        super().__init__()
        self.model = model
        self.extractor = FeatureExtractor(model, layer_names, dataset_name)
        self.regressor = upstream().LayerRegressionMLP(input_dim, 512, hidden_dim)

    def forward(self, images):
        logits, target, values = self.extractor(images)
        vector = torch.cat([values[name] for name in self.extractor.layer_names], 1)
        return logits, (self.regressor(vector) - target).square().mean(1)


def update_candidates(best_images, best_logits, best_scores, images, logits, scores, labels):
    """A successful error always wins over correct candidates; then lower score."""
    wrong, old_wrong = logits.argmax(1).ne(labels), best_logits.argmax(1).ne(labels)
    old_margin = best_logits.masked_fill(F.one_hot(labels, best_logits.shape[1]).bool(), -torch.inf).amax(1) - best_logits.gather(1, labels[:, None]).squeeze(1)
    margin = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1) - logits.gather(1, labels[:, None]).squeeze(1)
    better = (wrong & ~old_wrong) | (wrong & old_wrong & scores.lt(best_scores)) | (~wrong & ~old_wrong & margin.gt(old_margin))
    best_images[better] = images.detach()[better]
    best_logits[better] = logits.detach()[better]
    best_scores[better] = scores.detach()[better]


def joint_pgd(detector, originals, labels, warm, calibration, config, seed):
    """Targeted joint PGD, retaining every valid accepted-error witness.

    Gradients pass through source features, target features and LR. Success is
    checked with actual argmax, raw pixel bounds and the frozen threshold, at
    every iterate. Ordinary PGD warm starts count in the union as well.
    """
    epsilon, tau = float(config['epsilon']), float(calibration['threshold'])
    scale = max(float(calibration['score_scale']), 1e-8)
    detector.eval().requires_grad_(False)
    with torch.no_grad():
        logits, scores = detector(originals)
    best_images, best_logits, best_scores = originals.clone(), logits.clone(), scores.clone()
    correct = logits.argmax(1).eq(labels)
    order = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).argsort(1, descending=True)
    steps_count, observations, events = 0, 0, []

    def observe(images):
        nonlocal observations
        with torch.no_grad():
            out, score = detector(images)
            if not torch.isfinite(score).all() or not torch.isfinite(out).all():
                raise FloatingPointError('Non-finite adaptive candidate')
            if float((images - originals).abs().max()) > epsilon + 1e-6 or images.min() < 0 or images.max() > 1:
                raise AssertionError('Candidate violates pixel or norm bounds')
            update_candidates(best_images, best_logits, best_scores, images, out, score, labels)
            observations += 1
            solved = correct & best_logits.argmax(1).ne(labels) & best_scores.le(tau)
        return solved

    solved = observe(warm)
    generator = torch.Generator(device=originals.device).manual_seed(seed)
    for target_rank in range(min(int(config['targets']), logits.shape[1] - 1)):
        for strength in config['lambdas']:
            for restart in range(int(config['restarts'])):
                if (solved | ~correct).all():
                    break
                if target_rank == 0 and strength == config['lambdas'][0] and restart == 0:
                    current = warm.clone()
                else:
                    current = (originals + torch.empty_like(originals).uniform_(-epsilon, epsilon, generator=generator)).clamp(0, 1)
                for step in range(int(config['steps']) + 1):
                    solved = observe(current)
                    active = correct & ~solved
                    if not active.any() or step == int(config['steps']):
                        break
                    with torch.enable_grad():
                        x = current.detach().requires_grad_(True)
                        out, score = detector(x)
                        target = order[:, target_rank]
                        other = out.masked_fill(F.one_hot(target, out.shape[1]).bool(), -torch.inf).amax(1)
                        margin = out.gather(1, target[:, None]).squeeze(1) - other
                        loss = F.relu(float(config['kappa']) - margin)
                        loss = loss + float(strength) * F.relu((score - tau) / scale + float(config['acceptance_slack']))
                        grad = torch.autograd.grad(loss[active].sum(), x)[0]
                    if not torch.isfinite(grad).all():
                        raise FloatingPointError('Non-finite joint PGD gradient')
                    alpha = float(config['step_size']) * (1 if step < int(config['steps']) * .5 else .25)
                    with torch.no_grad():
                        current = x - alpha * grad.sign()
                        current = torch.maximum(torch.minimum(current, originals + epsilon), originals - epsilon).clamp(0, 1)
                        current[solved] = best_images[solved]
                    steps_count += 1
                events.append({'target_rank': target_rank, 'lambda': float(strength), 'restart': restart,
                               'last_step': step, 'accepted_errors': int(solved.sum())})
    return best_images.detach(), best_logits.detach(), best_scores.detach(), {
        'events': events, 'gradient_update_batches': steps_count, 'observed_candidate_batches': observations,
        'accepted_errors': int((correct & best_logits.argmax(1).ne(labels) & best_scores.le(tau)).sum()),
    }
