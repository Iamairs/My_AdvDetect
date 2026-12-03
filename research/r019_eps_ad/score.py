"""VP-SDE score matching and expected perturbation scores."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "EPS-AD"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
_ncsnpp = importlib.import_module("score_sde.models.ncsnpp")
_sde = importlib.import_module("score_sde.sde_lib")
if not all(Path(module.__file__).resolve().is_relative_to(UPSTREAM) for module in (_ncsnpp, _sde)):
    raise ImportError("MSTAR EPS-AD requires the pinned Score-SDE modules")


class ScoreModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        model = SimpleNamespace(**config["model"])
        if model.num_scales != 1000 or model.embedding_type != "positional" or model.scale_by_sigma:
            raise ValueError("EPS-AD uses continuous VP noise prediction with positional time labels 0–999")
        if not 0 < model.beta_min < model.beta_max:
            raise ValueError("Expected 0 < beta_min < beta_max")
        settings = SimpleNamespace(model=model, data=SimpleNamespace(**config["data"]))
        if not settings.data.centered or settings.data.num_channels != 1:
            raise ValueError("MSTAR score model requires one centered channel")
        self.network = _ncsnpp.NCSNpp(settings)
        self.sde = _sde.VPSDE(beta_min=model.beta_min, beta_max=model.beta_max, N=model.num_scales)

    def forward(self, images, times, noise):
        mean, std = self.sde.marginal_prob(2 * images - 1, times)
        std = std[:, None, None, None]
        predicted_noise = self.network(mean + std * noise, times * (self.sde.N - 1)).float()
        return predicted_noise, std

    def loss(self, images, times, noise):
        predicted, _ = self(images, times, noise)
        return (predicted - noise).square().mean()

    def eps_prefixes(self, images, prefixes, generator):
        """Average forward VP probes at t = 1/1000 through each requested cutoff."""
        prefixes = set(prefixes)
        if not prefixes or min(prefixes) < 1 or max(prefixes) > self.sde.N:
            raise ValueError("EPS probe count is outside the VP time grid")
        total = torch.zeros_like(images)
        for step in range(1, max(prefixes) + 1):
            times = images.new_full((len(images),), step / self.sde.N)
            noise = torch.randn(images.shape, device=images.device, dtype=images.dtype, generator=generator)
            prediction, std = self(images, times, noise)
            total = total - prediction / std
            if step in prefixes:
                yield step, total / step
