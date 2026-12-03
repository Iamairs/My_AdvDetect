"""EPS-AD deep-kernel training and batched MMD against a clean reference."""
from __future__ import annotations

import importlib.util
import math

import torch
from torch import nn

from .score import UPSTREAM

_spec = importlib.util.spec_from_file_location("eps_ad_upstream_d_net", UPSTREAM / "D_net.py")
_upstream = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_upstream)


def squared_distances(left, right):
    return (left.square().sum(1, keepdim=True) + right.square().sum(1)
            - 2 * (left @ right.T)).clamp_min(0)


class DeepKernel(nn.Module):
    def __init__(self, image_size, feature_dim, mixture):
        super().__init__()
        if not 0 < mixture < 1:
            raise ValueError("Kernel mixture must be between 0 and 1")
        upstream = _upstream.Discriminator(channels=1, img_size=image_size, feature_dim=feature_dim)
        self.encoder = upstream.model
        self.feature = upstream.feature
        self.log_input_width = nn.Parameter(torch.zeros(()))
        self.log_feature_width = nn.Parameter(torch.zeros(()))
        self.mixture_logit = nn.Parameter(torch.tensor(math.log(mixture / (1 - mixture))))

    def forward(self, values):
        return self.feature(self.encoder(values).flatten(1))

    @torch.no_grad()
    def initialize_widths(self, clean):
        features = self(clean)
        input_width = torch.pdist(clean.flatten(1)).square().median().clamp_min(1e-6)
        feature_width = torch.pdist(features).square().median().clamp_min(1e-6)
        self.log_input_width.copy_(input_width.log())
        self.log_feature_width.copy_(feature_width.log())

    def gram(self, x, y, fx, fy):
        input_rbf = (-squared_distances(x, y) / self.log_input_width.clamp(-14, 30).exp()).exp()
        feature_rbf = (-squared_distances(fx, fy) / self.log_feature_width.clamp(-14, 30).exp()).exp()
        mix = self.mixture_logit.sigmoid()
        return input_rbf * ((1 - mix) * feature_rbf + mix)

    def loss(self, clean, perturbed, variance_floor):
        if len(clean) != len(perturbed) or len(clean) < 2:
            raise ValueError("MMD fitting requires equal groups with at least two EPS per group")
        fx, fy = self(torch.cat((clean, perturbed))).chunk(2)
        x, y = clean.flatten(1), perturbed.flatten(1)
        xx, yy = self.gram(x, x, fx, fx), self.gram(y, y, fy, fy)
        xy = self.gram(x, y, fx, fy)
        statistic = xx + yy - xy - xy.T
        size = len(x)
        mmd = (statistic.sum() - statistic.diagonal().sum()) / (size * (size - 1))
        row_sums = statistic.sum(1) / size
        v1 = row_sums.square().sum() / size
        v2 = statistic.sum() / (size * size)
        variance = 4 * (v1 - v2.square())
        return -mmd * (variance.clamp_min(0) + variance_floor).rsqrt()

    def reference(self, eps):
        features = self(eps)
        vectors = eps.flatten(1)
        # K(x, x) = 1. Add the bias term once for the fixed reference bank.
        constant = 1 + self.gram(vectors, vectors, features, features).mean()
        return vectors, features, constant

    def score(self, eps, reference):
        vectors, features, constant = reference
        query = eps.flatten(1)
        return constant - 2 * self.gram(query, vectors, self(eps), features).mean(1)
