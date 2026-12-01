"""用完整GAP特征检查主分类器类别的正常支持；非鲁棒性保证。"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from research.mechanisms.common import StageBackbone


def fit_gaussian_support(values, labels, classes, shrinkage=0.1):
    """共享类内对角协方差；参数只从指定正常reference数据估计。"""
    if not 0 < shrinkage <= 1:
        raise ValueError('shrinkage must be in (0,1]')
    x = values.detach().cpu().double()
    y = labels.detach().cpu()
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    x = (x - mean) / std
    if any(int((y == c).sum()) < 2 for c in range(classes)):
        raise ValueError('Each class needs >=2 reference images')
    centers = torch.stack([x[y == c].mean(0) for c in range(classes)])
    residual = x - centers[y]
    variance = residual.square().sum(0) / (len(x) - classes)
    isotropic = variance.mean()
    variance = ((1 - shrinkage) * variance + shrinkage * isotropic).clamp_min(1e-8)
    precision = torch.diag(variance.reciprocal())
    weights = precision @ centers.T
    bias = -0.5 * (centers * (centers @ precision)).sum(1)
    return {k: v.float() for k, v in dict(mean=mean, std=std, centers=centers,
            precision=precision, weights=weights, bias=bias).items()}


def support_values(values, state, classes=None):
    z = (values - state['mean'].to(values)) / state['std'].to(values)
    scores = z @ state['weights'].to(values) + state['bias'].to(values)
    classes = scores.argmax(1) if classes is None else classes
    selected = scores.gather(1, classes[:, None]).squeeze(1)
    competitor = scores.masked_fill(F.one_hot(classes, scores.shape[1]).bool(), -torch.inf).amax(1)
    gap = competitor - selected  # 越大，正常参考越不支持主分类器的当前类别。
    residual = z - state['centers'].to(values)[classes]
    distance = ((residual @ state['precision'].to(values)) * residual).sum(1) / z.shape[1]
    return gap, distance, scores


class ReferenceSupport:
    modes = ('early_gap', 'full_gap', 'full_distance')

    def __init__(self, model, shrinkage=0.1):
        self.model = model.eval().requires_grad_(False)
        self.view = StageBackbone(model)
        self.shrinkage = shrinkage
        self.states = {}

    def features(self, images):
        logits, maps = self.view.forward(images)
        vectors = [F.adaptive_avg_pool2d(v, 1).flatten(1) for v in maps]
        early = torch.cat(vectors[:2], 1)
        full = torch.cat(vectors[1:], 1)
        return logits, {'early': early, 'full': full, 'last': vectors[-1]}

    def fit_features(self, features, labels, classes):
        self.states = {name: fit_gaussian_support(features[name], labels, classes, self.shrinkage)
                       for name in ('early', 'full')}

    def evaluate(self, images, names=None, classes=None):
        logits, features = self.features(images)
        return self.evaluate_features(logits, features, names, classes)

    def evaluate_features(self, logits, features, names=None, classes=None):
        names = list(self.modes) if names is None else names
        classes = logits.argmax(1) if classes is None else classes
        result, auxiliary = {}, {}
        for group in ('early', 'full'):
            if any(name.startswith(group) for name in names):
                gap, distance, support = support_values(features[group], self.states[group], classes)
                auxiliary[group] = support
                if f'{group}_gap' in names:
                    result[f'{group}_gap'] = gap
                if f'{group}_distance' in names:
                    result[f'{group}_distance'] = distance
        return logits, result, auxiliary
