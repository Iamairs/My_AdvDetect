"""Energy, feature squeezing, Mahalanobis and LID baselines.

Scores always increase with anomaly. FS uses an explicitly requested BPDA only
when gradients are enabled; the forward quantization values remain identical.
MD and LID use documented GAP stage features in this ResNet adaptation.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


def stage_features(model, x, stages):
    logits, maps = model.forward_with_stages(x)
    return logits, [F.adaptive_avg_pool2d(maps[s - 1], 1).flatten(1) for s in stages]


class EnergyDetector(nn.Module):
    def __init__(self, model, temperature=1.):
        super().__init__()
        if temperature <= 0:
            raise ValueError('Energy temperature must be positive')
        self.model, self.temperature = model, float(temperature)

    def forward(self, x):
        logits = self.model(x)
        return logits, -self.temperature * torch.logsumexp(logits / self.temperature, 1)


class FeatureSqueezingDetector(nn.Module):
    def __init__(self, model, bits=5, median_kernel=2):
        super().__init__()
        self.model, self.bits, self.kernel = model, int(bits), int(median_kernel)
        self.bpda = False

    def squeeze(self, x):
        levels = 2 ** self.bits - 1
        quantized = torch.round(x * levels) / levels
        if self.bpda and torch.is_grad_enabled():
            quantized = x + (quantized - x).detach()
        k = self.kernel
        left, right = (k - 1) // 2, k // 2
        padded = F.pad(x, (left, right, left, right), mode='reflect')
        windows = padded.unfold(2, k, 1).unfold(3, k, 1).flatten(-2)
        median = windows.median(-1).values
        return quantized, median

    def forward(self, x):
        logits = self.model(x)
        p = logits.softmax(1)
        scores = [(p - self.model(v).softmax(1)).abs().sum(1) for v in self.squeeze(x)]
        return logits, torch.stack(scores).amax(0)


class MahalanobisDetector(nn.Module):
    def __init__(self, model, stages=(1, 2, 3, 4), shrinkage=.1):
        super().__init__()
        self.model, self.stages, self.shrinkage = model, list(stages), float(shrinkage)
        self.scales = None
        self.layer_weights = None

    def fit_features(self, features, labels, nclasses):
        self.means, self.precisions = [], []
        for value in features:
            z = value.double()
            means = torch.stack([z[labels == c].mean(0) for c in range(nclasses)])
            if not torch.isfinite(means).all():
                raise ValueError('MD fit data must contain every class')
            residual = z - means[labels]
            covariance = residual.T @ residual / max(len(z) - nclasses, 1)
            average = covariance.trace() / z.shape[1]
            covariance = (1 - self.shrinkage) * covariance + self.shrinkage * average * torch.eye(z.shape[1])
            covariance += torch.eye(z.shape[1]) * max(float(average) * 1e-6, 1e-8)
            self.means.append(means.float())
            self.precisions.append(torch.linalg.inv(covariance).float())

    def vector(self, x):
        logits, features = stage_features(self.model, x, self.stages)
        values = []
        for z, mean, precision in zip(features, self.means, self.precisions):
            delta = z[:, None] - mean.to(z)[None]
            values.append(torch.einsum('bcd,de,bce->bc', delta, precision.to(z), delta).amin(1))
        return logits, torch.stack(values, 1)

    def forward(self, x):
        logits, values = self.vector(x)
        if self.scales is None:
            raise RuntimeError('Fit MD scale using fitting data before scoring')
        return logits, (values / self.scales.to(values)).mean(1)


def lid_mle(query, reference, neighbors):
    """MLE from k strictly positive nearest distances, without self-neighbors."""
    if neighbors < 2 or len(reference) < neighbors:
        raise ValueError('LID requires at least k>=2 reference samples')
    distances = torch.cdist(query, reference.to(query))
    distances = distances.masked_fill(distances <= 1e-7, torch.inf)
    nearest = distances.topk(neighbors, largest=False, sorted=True).values.clamp_min(1e-12)
    if not torch.isfinite(nearest).all():
        raise ValueError('Too few positive LID neighbor distances')
    denominator = (nearest / nearest[:, -1:]).log().mean(1)
    return -1. / denominator.clamp_max(-1e-8)


class LIDDetector(nn.Module):
    def __init__(self, model, stages=(2, 3, 4), neighbors=20):
        super().__init__()
        self.model, self.stages, self.neighbors = model, list(stages), int(neighbors)
        self.references = []

    def vector(self, x):
        logits, features = stage_features(self.model, x, self.stages)
        return logits, torch.stack([lid_mle(z, r, self.neighbors) for z, r in zip(features, self.references)], 1)

    def fit_linear(self, features, targets, seed):
        self.mean, self.std, self.weight, self.bias = fit_linear(features, targets, seed)

    def forward(self, x):
        logits, vector = self.vector(x)
        return logits, linear_score(vector, self.mean, self.std, self.weight, self.bias)


def fit_linear(values, targets, seed, max_iter=500):
    scaler = StandardScaler().fit(np.asarray(values))
    normalized = scaler.transform(values)
    estimator = LogisticRegression(max_iter=max_iter, solver='liblinear', random_state=int(seed)).fit(normalized, targets)
    return tuple(torch.as_tensor(v, dtype=torch.float32) for v in
                 (scaler.mean_, np.maximum(scaler.scale_, 1e-8), estimator.coef_[0], estimator.intercept_[0]))


def linear_score(vector, mean, std, weight, bias):
    return ((vector - mean.to(vector)) / std.to(vector)) @ weight.to(vector) + bias.to(vector)
