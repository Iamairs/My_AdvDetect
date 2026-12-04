"""Backbone features and fitted detectors for the frozen MSTAR comparison."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from advdetect.detectors.baselines.lr import upstream
from advdetect.detectors.baselines.sar import lid_mle
from advdetect.optimization.simplex import FixedSimplexQP
from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform


class FeatureView(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.backbone_modules = dict(model.backbone.named_modules())
        self.stages = config['stages']
        self.lr_layers = config['lr_layers']
        self.head = config['head']
        self.stage_layout = config.get('stage_layout', 'nchw')
        if self.stage_layout not in {'nchw', 'nhwc'}:
            raise ValueError(f'Unsupported stage layout: {self.stage_layout}')

    def forward(self, images):
        return self.model(images)

    def capture(self, images, layers, head=False):
        values, handles = {}, []

        def capture_layer(name):
            def hook(_module, _inputs, output):
                values[name] = output
            return hook

        try:
            for name in dict.fromkeys(layers):
                handles.append(self.backbone_modules[name].register_forward_hook(capture_layer(name)))
            if head:
                handles.append(self.backbone_modules[self.head].register_forward_pre_hook(
                    lambda _module, args: values.update(head=args[0])))
            logits = self(images)
        finally:
            for handle in handles:
                handle.remove()
        return logits, values

    def stage_map(self, value):
        if value.ndim == 4:
            if self.stage_layout == 'nhwc':
                return value.permute(0, 3, 1, 2).contiguous()
            return value
        model = self.model.backbone
        height, width = model.patch_embed.grid_size
        tokens = value[:, model.num_prefix_tokens:]
        return tokens.transpose(1, 2).reshape(len(value), value.shape[-1], height, width)

    def forward_with_stages(self, images):
        logits, values = self.capture(images, self.stages)
        return logits, [self.stage_map(values[name]) for name in self.stages]

    def features(self, images):
        logits, values = self.capture(images, self.stages + self.lr_layers, head=True)
        stages = [F.adaptive_avg_pool2d(self.stage_map(values[name]), 1).flatten(1) for name in self.stages]
        layers = [values[name].flatten(1) for name in self.lr_layers]
        slices = [vector[:, int(.2 * vector.shape[1]):int(.8 * vector.shape[1])] for vector in layers]
        return logits, stages, torch.cat(slices, 1), values['head'].flatten(1)


@torch.no_grad()
def collect(view, images, batch_size):
    logits, stages, vectors, targets = [], [], [], []
    for batch in images.split(batch_size):
        scores, maps, inputs, target = view.features(batch)
        logits.append(scores)
        stages.append([item.cpu() for item in maps])
        vectors.append(inputs.cpu())
        targets.append(target.cpu())
    return torch.cat(logits), [torch.cat(items) for items in zip(*stages)], torch.cat(vectors), torch.cat(targets)


@torch.no_grad()
def lr_scores(model, vectors, targets, batch_size):
    device = next(model.parameters()).device
    inputs = zip(vectors.split(batch_size), targets.split(batch_size), strict=True)
    return torch.cat([(model(x.to(device)) - y.to(device)).square().mean(1).cpu() for x, y in inputs])


def fit_lr(train, val, labels, val_labels, config, seed, device):
    train_logits, _, vectors, targets = train
    val_logits, _, val_vectors, val_targets = val
    ids = torch.where(train_logits.argmax(1).cpu() == labels.cpu())[0]
    keep = val_logits.argmax(1).cpu() == val_labels.cpu()
    regressor = upstream().LayerRegressionMLP(vectors.shape[1], targets.shape[1], config['hidden_dim']).to(device)
    optimizer = torch.optim.Adam(regressor.parameters(), lr=config['learning_rate'], fused=device.type == 'cuda')
    batch_size = config['fit_batch_size']
    rng = torch.Generator().manual_seed(seed)
    best_loss, best, history = float('inf'), None, []
    for epoch in range(config['epochs']):
        for batch in ids[torch.randperm(len(ids), generator=rng)].split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = (regressor(vectors[batch].to(device)) - targets[batch].to(device)).square().mean()
            loss.backward()
            optimizer.step()
        val_loss = float(lr_scores(regressor, val_vectors[keep], val_targets[keep], batch_size).mean())
        if not np.isfinite(val_loss):
            raise FloatingPointError('Non-finite LR selection loss')
        history.append({'epoch': epoch + 1, 'selection_mse': val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best = {key: value.detach().cpu().clone() for key, value in regressor.state_dict().items()}
    regressor.load_state_dict(best)
    return regressor.eval().requires_grad_(False), history


def md_vectors(features, detector, device):
    values = []
    for stage, mean, precision in zip(detector.stages, detector.means, detector.precisions, strict=True):
        delta = features[stage - 1].to(device)[:, None] - mean.to(device)[None]
        values.append(torch.einsum('bcd,de,bce->bc', delta, precision.to(device), delta).amin(1).cpu())
    return torch.stack(values, 1)


def lid_vectors(features, detector, device):
    return torch.stack([lid_mle(features[stage - 1].to(device), reference, detector.neighbors).cpu()
                        for stage, reference in zip(detector.stages, detector.references, strict=True)], 1)


class SharedReferenceScore:
    def __init__(self, features, labels, nclasses, config, seed):
        selected = [features[stage - 1] for stage in config['stages']]
        self.config = config
        self.transforms = [fit_transform(stage, config['pca_dim']) for stage in selected]
        joined = self.embed(features)
        ids = []
        for label in range(nclasses):
            candidates = torch.where(labels == label)[0]
            local = choose_medoids(joined[candidates], config['references_per_class'], seed + label)
            ids.append(candidates[local])
        self.ids = torch.stack(ids)
        self.banks = joined[self.ids]
        gram = self.banks @ self.banks.transpose(1, 2) / joined.shape[1]
        gram += config['eta'] * torch.eye(gram.shape[-1], dtype=gram.dtype)
        self.gram = gram
        self.solver = FixedSimplexQP(gram)
        self.max_gap = 0.0

    def embed(self, features):
        selected = [features[stage - 1] for stage in self.config['stages']]
        values = [transform(part, stats) for part, stats in zip(selected, self.transforms, strict=True)]
        return torch.cat(values, 1).double()

    def score(self, features, classes, batch_size):
        values = self.embed(features)
        scores = []
        for batch, predicted in zip(values.split(batch_size), classes.cpu().split(batch_size), strict=True):
            refs = self.banks[predicted]
            linear = (refs @ batch.unsqueeze(-1)).squeeze(-1) / batch.shape[1]
            score, _, gap, _ = self.solver.value(self.gram[predicted], linear, batch.square().mean(1), predicted)
            self.max_gap = max(self.max_gap, float(gap.max()))
            if self.max_gap > self.config['gap_tolerance']:
                raise RuntimeError(f'CSRD QP gap exceeds tolerance: {self.max_gap}')
            scores.append(score)
        return torch.cat(scores)
