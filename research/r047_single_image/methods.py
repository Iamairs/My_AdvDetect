"""Two independent single-chip scores. Only offline fitting uses gradients."""
import itertools
import numpy as np
import torch
from scipy.linalg import null_space, solve
from scipy.special import softmax

from experiment import P, require

L, S = P["linear"], P["periodic"]
LINEAR = ["derivative", "free", "finite"]
PHASE = ["period", "period4", "phase_norm", "energy", "hf_fraction"]
BASE = ["msp", "margin", "maha"]
METHODS = LINEAR + PHASE + BASE
PERMS = np.array(list(itertools.permutations(range(S["primary"] ** 2))))


def forward(net, x):
    """Exact torchvision ResNet-18 forward through the frozen pooling layer."""
    b = net.backbone
    z = b.maxpool(b.relu(b.bn1(b.conv1(net.normalize(x)))))
    h = b.avgpool(b.layer4(b.layer3(b.layer2(b.layer1(z))))).flatten(1)
    return h, b.fc(h)


def unit(u):
    length = u.flatten(1).norm(dim=1)
    norm = length.clamp_min(L["floor"])
    return (u / norm[:, None, None, None]).masked_fill(
        (length <= L["floor"])[:, None, None, None], 0), length


def margin_direction(x, z, y):
    alt = z.detach().scatter(1, y[:, None], -torch.inf).argmax(1)
    idx = torch.arange(len(y), device=y.device)
    grad, = torch.autograd.grad((z[idx, alt] - z[idx, y]).sum(), x, retain_graph=True)
    return *unit(grad.detach()), alt


def directional(x, h, vectors):
    # Differentiate J^T u with respect to u. No derivative through the direction.
    dummy = torch.ones_like(h, requires_grad=True)
    adjoint, = torch.autograd.grad(h, x, dummy, create_graph=True)
    out = {}
    for i, (key, v) in enumerate(vectors.items()):
        out[key], = torch.autograd.grad(adjoint, dummy, v.detach(), retain_graph=i+1 < len(vectors))
    return out


def phase(x, period):
    """Mean product by (axis, lag, row % p, column % p), with equal group sizes."""
    b = S["border"]
    n, _, h, w = x.shape
    height, width = h-2*b, w-2*b
    require(b % period == height % period == width % period == 0, "phase alignment")
    require(b >= max(S["lags"]) + 1, "insufficient edge")
    products = []
    for dy, dx in ((0, 1), (1, 0)):
        d = x[:, 0].diff(dim=2 if dx else 1)
        base = d[:, b:b+height, b:b+width]
        for k in S["lags"]:
            i, j = b+k*dy, b+k*dx
            products.append(base * d[:, i:i+height, j:j+width])
    a = torch.stack(products, dim=1)
    grouped = a.reshape(n, len(products), height//period, period, width//period, period)
    m = grouped.mean((2, 4)).flatten(2)
    return m - m.mean(2, keepdim=True)


def energy(x):
    return (x.diff(dim=-1).square().mean((1,2,3)) + x.diff(dim=-2).square().mean((1,2,3))) / 2


def hf_fraction(x):
    h, w = x.shape[-2:]
    freq = torch.fft.fftfreq(h, device=x.device)[:, None] ** 2 + torch.fft.fftfreq(w, device=x.device) ** 2
    p = torch.fft.fft2(x[:, 0] - x[:, 0].mean((1,2), keepdim=True)).abs().square()
    return p[:, freq >= S["high_frequency"] ** 2].sum(1) / p.sum((1, 2)).clamp_min(1e-20)


def output_stats(z):
    z = z.astype(float)
    p = softmax(z, axis=1).max(1)
    two = -np.sort(-z, axis=1)[:, :2]
    return p, two[:, 0] - two[:, 1]


def projection(cov, target, basis):
    reduced = basis.T @ cov @ basis
    v = basis @ solve(reduced, basis.T @ target, assume_a="pos")
    require(np.linalg.norm(v) > L["floor"], "vanishing direction")
    return v / np.linalg.norm(v)


def fit_linear(a, labels):
    h = a["h"].astype(float)
    mu, sd = h.mean(0), h.std(0, ddof=1)
    sd = np.where(sd > L["floor"], sd, 1.)
    h = (h-mu) / sd
    target = a["slope"].astype(float).mean(0) / sd
    p, m = output_stats(a["z"])
    stats = np.column_stack((a["z"], p, m))
    stats = (stats - stats.mean(0)) / np.maximum(stats.std(0, ddof=1), L["floor"])
    cross = (h.T @ stats)/(len(h)-1)
    u = null_space(cross.T)
    eye = np.eye(h.shape[1])
    cov = h.T @ h / (len(h)-1) + L["ridge"] * eye
    finite = a["finite_gap"].astype(float).mean(0) / sd
    weights = np.column_stack((projection(cov, target, u), projection(cov, target, eye),
                               projection(cov, finite, u)))
    # Unit empirical SD on fit chips, for interpreting slopes and shifts.
    weights /= (h @ weights).std(0, ddof=1)
    require(np.max(np.abs(cross.T @ weights[:, [0, 2]])) < 1e-8, "projection")
    means = np.stack([h[labels == i].mean(0) for i in range(a["z"].shape[1])])
    r = h - means[labels]
    precision = solve(r.T @ r / (len(h)-len(means)) + L["ridge"]*eye, eye, assume_a="pos")
    return dict(mu=mu, sd=sd, weights=weights, means=means, precision=precision,
                rank=np.array(h.shape[1]-u.shape[1]), cross=cross)


def fit_period(a):
    d = {}
    for key in ("p2", "p4"):
        template = a["grad_"+key].astype(float).mean(0)
        length = np.linalg.norm(template)
        require(length > 0, key)
        d["template_"+key] = template / length
        d["center_"+key] = a[key].astype(float).mean(0)
    return d


def periodic_scores(p2, p4, params):
    u = p2.astype(float) - params["center_p2"]
    # All 24 permutations share the same relabeling across axes and lags.
    templates = params["template_p2"][:, PERMS].transpose(1, 0, 2)
    perm = u.reshape(len(u), -1) @ templates.reshape(len(PERMS), -1).T
    v = p4.astype(float) - params["center_p4"]
    return dict(period=perm[:, 0], permutations=perm,
                period4=(v * params["template_p4"]).sum((1, 2)),
                phase_norm=np.linalg.norm(u, axis=(1, 2)))


def single_scores(a, params):
    h = (a["h"].astype(float) - params["mu"]) / params["sd"]
    p, gap = output_stats(a["z"])
    result = dict(pred=a["z"].argmax(1), msp=1-p, margin=-gap)
    result.update(zip(LINEAR, (h @ params["weights"]).T))
    centers = params["means"]
    hp = h @ params["precision"]
    dist = ((hp * h).sum(1, keepdims=True) - 2 * hp @ centers.T
            + ((centers @ params["precision"]) * centers).sum(1))
    result["maha"] = dist.min(1)
    result.update(energy=a["energy"], hf_fraction=a["hf_fraction"])
    result.update(periodic_scores(a["p2"], a["p4"], params))
    return result
