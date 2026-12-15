"""Differentiable equivalent of the frozen angle-conditioned subspace score."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from research.r024_csrd_model_discovery.discover import pool


class Encoder(nn.Module):
    def __init__(self, model, taps):
        super().__init__()
        self.model = model
        self.taps = taps
        self.layers = dict(model.backbone.named_modules())
        self.prefix = int(getattr(model.backbone, "num_prefix_tokens", 0))

    def forward(self, images):
        features, handles = {}, []

        def hook(name):
            def capture(_module, _inputs, output):
                features[name] = pool(output, self.prefix)
            return capture

        try:
            for name in self.taps:
                handles.append(self.layers[name].register_forward_hook(hook(name)))
            logits = self.model(images)
        finally:
            for handle in handles:
                handle.remove()
        return logits, [features[name] for name in self.taps]


class AspectDetector(nn.Module):
    def __init__(self, encoder, state):
        super().__init__()
        self.encoder = encoder
        self.layer_count = len(state["pca"])
        for i, pca in enumerate(state["pca"]):
            for name in ("mean", "basis", "std"):
                self.register_buffer(f"{name}_{i}", pca[name])
        for name in ("means", "bases", "sigmas"):
            self.register_buffer(name, state[name])
        self.parallel_sigma = state["parallel_sigma"]

    def encode(self, images):
        logits, layers = self.encoder(images)
        coordinates = [
            ((layer.double() - getattr(self, f"mean_{i}")) @ getattr(self, f"basis_{i}"))
            / getattr(self, f"std_{i}") for i, layer in enumerate(layers)
        ]
        return logits, torch.cat(coordinates, 1)

    def score_coordinates(self, values, classes, bins):
        delta = values - self.means[classes, bins]
        direction = torch.bmm(delta.unsqueeze(1), self.bases[classes, bins]).squeeze(1)
        perpendicular = (delta.square().sum(1) - direction.square().sum(1)).clamp_min(0)
        excess = F.relu(direction.abs() - self.parallel_sigma * self.sigmas[classes, bins])
        return (perpendicular + excess.square().sum(1)) / values.shape[1]

    def forward(self, images, bins, classes=None):
        logits, values = self.encode(images)
        if classes is None:
            classes = logits.argmax(1)
        return logits, self.score_coordinates(values, classes, bins)


@torch.no_grad()
def evaluate(detector, images, bins, batch_size):
    predictions, scores = [], []
    device = detector.means.device
    for start in range(0, len(images), batch_size):
        stop = min(start + batch_size, len(images))
        logits, score = detector(images[start:stop].to(device), bins[start:stop].to(device))
        predictions.append(logits.argmax(1).cpu())
        scores.append(score.cpu())
    return torch.cat(predictions).numpy(), torch.cat(scores).numpy()


def joint_attack(detector, original, labels, bins, warm_starts, tau, scale, config, seed):
    """Keep real argmax-branch witnesses while optimizing fixed wrong classes."""
    started = time.perf_counter()
    device = original.device
    epsilon = config["epsilon"]
    with torch.no_grad():
        logits, _ = detector.encode(original)
        clean_prediction = logits.argmax(1)
        eligible = clean_prediction.eq(labels)
        order = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).argsort(1, descending=True)
    best = warm_starts[-1].clone()
    best_score = torch.full((len(original),), torch.inf, dtype=torch.float64, device=device)
    solved = ~eligible
    gradients = 0
    tags = torch.full((len(original), 5), -1, dtype=torch.int32, device=device)
    events = []

    @torch.no_grad()
    def inspect(candidate, ids, tag=(-1, -1, -1, -1, -1)):
        # Acceptance uses the same full batch geometry as the final rescore.
        # The gradient calculation may still use a smaller active subset.
        verification = best.clone()
        verification[ids] = candidate
        full_logits, full_values = detector.encode(verification)
        full_prediction = full_logits.argmax(1)
        full_scores = detector.score_coordinates(full_values, full_prediction, bins)
        prediction, scores = full_prediction[ids], full_scores[ids]
        valid = (candidate - original[ids]).flatten(1).abs().amax(1).le(epsilon + 1e-6)
        valid &= candidate.flatten(1).amin(1).ge(0) & candidate.flatten(1).amax(1).le(1)
        wrong = prediction.ne(labels[ids]) & eligible[ids] & valid
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite deployed-branch score")
        improve = wrong & scores.lt(best_score[ids])
        selected = ids[improve]
        best[selected] = candidate[improve]
        best_score[selected] = scores[improve]
        tags[selected] = torch.tensor(tag, dtype=torch.int32, device=device)
        solved[ids] |= wrong & scores.le(tau)

    all_ids = torch.arange(len(original), device=device)
    inspect(original, all_ids)
    for warm in warm_starts:
        inspect(warm, all_ids)
    for profile_index, profile in enumerate(config["profiles"]):
        before = int((solved & eligible).sum())
        rng = torch.Generator(device=device).manual_seed(seed + profile_index * 100003)
        for rank in range(min(profile["targets"], order.shape[1])):
            for weight_index, weight in enumerate(profile["lambdas"]):
                for restart in range(profile["restarts"]):
                    active = torch.where(~solved)[0]
                    if not len(active):
                        break
                    if restart == 0:
                        candidate = best[active].clone()
                    else:
                        noise = (2 * torch.rand(original[active].shape, generator=rng, device=device) - 1) * epsilon
                        candidate = (original[active] + noise).clamp(0, 1)
                    for step in range(profile["steps"] + 1):
                        with torch.enable_grad():
                            x = candidate.detach().requires_grad_(True)
                            logits, values = detector.encode(x)
                            inspect(x.detach(), active,
                                    (profile_index, rank, weight_index, restart, step))
                            remain = ~solved[active]
                            if not remain.any() or step == profile["steps"]:
                                break
                            target = order[active, rank]
                            selected = logits.gather(1, target[:, None]).squeeze(1)
                            others = logits.scatter(1, target[:, None], -torch.inf).amax(1)
                            classification = F.relu(others - selected + config["kappa"])
                            targeted_score = detector.score_coordinates(values, target, bins[active])
                            loss = classification + weight * F.relu(targeted_score - tau) / scale
                            gradient = torch.autograd.grad(loss[remain].sum(), x)[0]
                        if not torch.isfinite(gradient).all():
                            raise FloatingPointError("Nonfinite adaptive input gradient")
                        alpha = epsilon * config["alpha_fraction"] * (1 - .9 * step / profile["steps"])
                        with torch.no_grad():
                            candidate = x - alpha * gradient.sign()
                            candidate = torch.minimum(torch.maximum(candidate, original[active] - epsilon),
                                                      original[active] + epsilon).clamp(0, 1)
                            active = active[remain]
                            candidate = candidate[remain].detach()
                        gradients += int(remain.sum())
        events.append({"profile": profile["name"], "before": before,
                       "after": int((solved & eligible).sum()), "gradient_images": gradients})
        print(f"  {profile['name']}: jointly bypassed {int((solved & eligible).sum())}/"
              f"{int(eligible.sum())}; gradient images {gradients}", flush=True)
    with torch.no_grad():
        logits, scores = detector(best, bins)
        predicted = logits.argmax(1)
        actual = eligible & predicted.ne(labels) & scores.le(tau)
        if not torch.equal(actual, solved & eligible):
            mismatch = torch.where(actual != (solved & eligible))[0]
            raise AssertionError(
                f"Stored witnesses differ from full-batch acceptance: ids={mismatch.tolist()}, "
                f"scores={scores[mismatch].tolist()}, tau={tau}"
            )
        norm = (best - original).flatten(1).abs().amax(1)
        assert norm.max() <= epsilon + 1e-6
    return {
        "images": best.cpu().numpy(), "predictions": predicted.cpu().numpy(),
        "scores": scores.cpu().numpy(), "eligible": eligible.cpu().numpy(),
        "linf": norm.cpu().numpy(), "tags": tags.cpu().numpy(), "events": events,
        "gradient_images": gradients, "seconds": time.perf_counter() - started,
    }
