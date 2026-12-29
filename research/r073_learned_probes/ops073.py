"""三种可训练干预。图像级变换与接收原分类器中间特征的变换互相独立。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
PREV = ROOT / P["previous"]
OUT = ROOT / P["output"]
T = P["training"]
C = P["probes"]
E = P["evaluation"]
sys.path.insert(0, str(PREV))

import base071 as base  # noqa: E402
from probes071 import Local, local_stats, mask_proj, polytope  # noqa: E402

base.check(base.HERE == PREV and T["channels"] == base.T["channels"], "local network definition")
base.check(base.digest(PREV / "analyze071.py") == P["reader_sha"], "archive reader")


def residual(block, h):
    # Avoid the final in-place ReLU. Keep both the signed response and the usual output.
    z = block.relu(block.bn1(block.conv1(h)))
    z = block.bn2(block.conv2(z))
    return z + (h if block.downsample is None else block.downsample(h))


def trunk(net, x):
    m = net.backbone
    h = m.maxpool(m.relu(m.bn1(m.conv1(net.normalize(x)))))
    return residual(m.layer4[0], m.layer3(m.layer2(m.layer1(h))))


def tail(net, h):
    m = net.backbone
    u = residual(m.layer4[1], F.relu(h))
    maps = F.relu(u)
    return u.mean((-2, -1)), maps, m.fc(maps.mean((-2, -1)))


def mean_square(x):
    return x.flatten(1).square().mean(1)


def detail_basis(ref):
    return ref.new_tensor([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]]) * 0.5


def turn_pair(x, raw):
    """Two equal-size steps. Their radial component is fixed, their tangent direction learned."""
    p = F.pixel_unshuffle(x, 2)
    d = p - p.mean(1, True)
    alpha = C["turn"]["attenuation"]
    h = p - alpha * d
    eps = C["turn"]["eps"]
    basis = detail_basis(p)
    detail = torch.einsum("ij,bjhw->bihw", basis, p)
    n = detail.norm(dim=1, keepdim=True)
    unit = detail / n.clamp_min(eps)
    # Near a pole use the coordinate least aligned with the radius.
    axis = F.one_hot(unit.abs().argmin(1), 3).permute(0, 3, 1, 2).to(p)
    tangent = torch.linalg.cross(unit, raw.expand_as(unit), dim=1)
    fallback = torch.linalg.cross(unit, axis, dim=1)
    tangent = torch.where(tangent.norm(dim=1, keepdim=True) < eps, fallback, tangent)
    tangent = F.normalize(tangent, dim=1, eps=eps)
    # Every zero-mean unit vector in R^4 has maximum coordinate <= sqrt(3)/2.
    room = torch.minimum(h, 1 - h).amin(1, True).clamp_min(0)
    length = torch.minimum(alpha * n, room * (2 / 3**0.5))
    length = torch.where(n > eps, length, 0.0)
    change = length * torch.einsum("ij,bihw->bjhw", basis, tangent)
    stack = torch.stack((h + change, h - change), dim=1)
    return F.pixel_shuffle(stack.flatten(0, 1), 2).unflatten(0, (len(x), 2)).clamp(0, 1)


class Turn(nn.Module):
    def __init__(self):
        super().__init__()
        self.axis = Local(6, 3)

    def raw(self, x):
        return self.axis(local_stats(F.pixel_unshuffle(x, 2)))

    def forward(self, x):
        return turn_pair(x, self.raw(x))


def random_axis(device):
    g = torch.Generator(device=device).manual_seed(C["turn"]["random_seed"])
    return torch.randn(1, 3, 64, 64, device=device, generator=g)


def reflected_position(t, bias):
    """Compute sigmoid(bias-logit(t)) including the two endpoints."""
    odds = bias.exp() * (1 - t)
    return odds / (odds + t)


def mirror(x, model=None, parity=0):
    mask = mask_proj(x.device, parity)
    context, mid, width, t, sign = polytope(x, mask)
    bias = torch.zeros_like(t) if model is None else model(context)
    active = mask & (width > C["mirror"]["width_floor"])
    where = reflected_position(t, bias)
    # Exact zero-width cells are left alone.
    moved = torch.where(active, mid + (where - 0.5) * width * sign, F.pixel_unshuffle(x, 2))
    return F.pixel_shuffle(moved, 2).clamp(0, 1)


class BlindCentre(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Local(8, 1)
        nn.init.zeros_(self.net.end[-1].weight)
        nn.init.zeros_(self.net.end[-1].bias)

    def forward(self, context):
        return C["mirror"]["log_odds_bound"] * self.net(context).tanh()


class FeatureCentre(nn.Module):
    def __init__(self):
        super().__init__()
        k = C["hidden"]["keep"]
        w = C["hidden"]["bottleneck"]
        self.layers = nn.Sequential(nn.Conv2d(k, w, 1), nn.SiLU(), nn.Conv2d(w, 512 - k, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, visible):
        return self.layers(visible)


def fit_basis(tensor):
    """All 4x4 positions of the 512 fit images. Orthogonal axes in original channel units."""
    v = tensor.movedim(1, -1).reshape(-1, 512).cpu().double()
    mu = v.mean(0)
    v = v - mu
    w, q = torch.linalg.eigh((v.T @ v) / (len(v) - 1))
    q = q.flip(1)
    # Fix the arbitrary orientation of the empirical eigenvectors.
    q = q * q[q.abs().argmax(0), torch.arange(q.size(1))].sign()
    scale = w.flip(0).clamp_min(0).sqrt().clamp_min(C["hidden"]["floor"])
    return dict(
        mean=mu.float()[None, :, None, None],
        axes=q.T.float().contiguous(),
        scale=scale.float()[None, :, None, None],
    )


def hidden(h, basis, model=None):
    k = C["hidden"]["keep"]
    axes = basis["axes"]
    z = F.conv2d(h - basis["mean"], axes[:, :, None, None])
    a, b = z[:, :k], z[:, k:]
    if model is None:
        estimate = torch.zeros_like(b)
    else:
        estimate = model(a / basis["scale"][:, :k]) * basis["scale"][:, k:]
    # Visible coordinates remain fixed, hidden coordinates are reflected about estimate.
    return h + 2 * F.conv2d(estimate - b, axes[k:].T[:, :, None, None])


def random_basis(basis):
    g = torch.Generator().manual_seed(C["hidden"]["random_seed"])
    return {
        **basis,
        "axes": torch.linalg.qr(torch.randn(512, 512, generator=g, dtype=torch.float64))
        .Q.float()
        .to(basis["axes"]),
    }


def models():
    return dict(
        turn=Turn(), mirror=BlindCentre(), pixel=BlindCentre(), hidden=FeatureCentre(), local=FeatureCentre()
    )


def weight_names():
    return ["turn", "mirror", "pixel", "hidden", "local"]


def transform(name, probe, x, h, basis, parity=0):
    if name == "turn":
        return probe(x)
    if name in ("mirror", "pixel"):
        return mirror(x, probe, parity)[:, None]
    if name in ("hidden", "local"):
        return hidden(h, basis, probe)[:, None]
    raise ValueError(name)


def loss_on_batch(name, probe, net, x, h, original, basis, parity):
    y = transform(name, probe, x, h, basis, parity)
    if name == "local":
        return mean_square(y[:, 0] - h)
    if name == "pixel":
        return mean_square(y[:, 0] - x)
    v = y.flatten(0, 1)
    candidate = tail(net, v if name == "hidden" else trunk(net, v))[0]
    return (candidate.unflatten(0, (len(x), -1)) - original[:, None]).square().mean((1, 2))
