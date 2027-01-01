"""One frozen 512-vector, shared recurrent sparse inference, and an exact linear control."""
import os
import sys
from pathlib import Path

import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
T = P["train"]
N = P["steps"]
OUT = ROOT / P["output"]
sys.path.insert(0, str(HERE.parent / "r091_feature_dynamics"))
from inputs91 import (np, torch, pc, flow, S, read, write, save, check, digest, FIELDS,
                      checked_groups, calibrate, load_scores)
from torch import nn
from torch.nn import functional as F


def signature():
    files = ("protocol.yaml", "sparse92.py", "fit92.py", "run92.py")
    result = {f: digest(HERE/f) for f in files}
    result["inputs91"] = digest(HERE.parent/"r091_feature_dynamics"/"inputs91.py")
    return result


def prepare(rows, head):
    x = rows[P["features"]].astype(float)
    mu, sd, means, precision = pc.archive.md_fit(x, rows["label"])
    q = (x-mu)/sd - means[rows["label"]]
    cov = q.T @ q / (len(q) - len(means))
    eigen, basis = np.linalg.eigh(cov)
    eigen, basis = eigen[::-1].copy(), basis[:, ::-1].copy()
    check(eigen[-1] > 0 and eigen[0] > 0, "non-positive covariance")
    pca = basis / (eigen + P["linear_flow"]["ridge"])
    np.testing.assert_allclose(pca @ basis.T, precision, atol=1e-10, rtol=1e-9)
    return dict(mu=mu, sd=sd, means=means, precision=precision, rms=np.sqrt(np.mean(q**2)),
                weight=head["weight"].astype(float), bias=head["bias"].astype(float),
                eigen=eigen, basis=basis)


def centered(x, features, par, fit=None):
    classes = (features @ par["weight"].T + par["bias"]).argmax(1) if fit is None else fit
    return (x-par["mu"])/par["sd"] - par["means"][classes]


class Recurrent(nn.Module):
    """One tied dictionary. Step size makes the proximal update non-expansive in code."""
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.randn(T["width"], 512))
        with torch.no_grad():
            self.raw.copy_(F.normalize(self.raw, dim=1))

    def matrix(self):
        d = F.normalize(self.raw, dim=1)
        with torch.no_grad():
            lip = torch.linalg.eigvalsh(d.detach() @ d.detach().T)[-1]
            step = T["step_scale"] / lip
        return d, step

    def path(self, q, steps, lam):
        mat, step = self.matrix()
        dt = mat.T.contiguous()
        residual = q
        code = q.new_zeros(len(q), len(mat))
        for _ in range(steps):
            z = code + step*(residual @ dt)
            code = torch.sign(z)*F.relu(z.abs() - step*lam) if lam else z
            residual = q - code @ mat
            yield residual, code

    def forward(self, x, times):
        loss = 0.
        for t, (err, code) in enumerate(self.path(x, max(times), T["threshold"]), 1):
            if t in times:
                penalty = T["threshold"] * code.abs().sum(1)
                loss = loss + (0.5*err.square().sum(1) + penalty).mean()
        return loss / len(times)


def fitted():
    fit = read(OUT / "fit.json")
    check(fit["code"] == signature(), "training inputs")
    for k, d in fit["files"].items():
        check(digest(OUT/k) == d, k)
    nets = {}
    for v in ("multi", "one"):
        net = Recurrent()
        net.load_state_dict(torch.load(OUT / (v+".pt"), weights_only=True, map_location="cpu"))
        nets[v] = net.eval().requires_grad_(False).double()
    with np.load(OUT/"params.npz", allow_pickle=False) as z:
        return nets, dict(z), fit["scenes"]


def linear(q, par):
    """r(t) = exp(-C t) r(0). Integrate the ridge-regularized energy analytically."""
    lam, basis = par["eigen"], par["basis"]
    power = np.square(q @ basis)
    rates = lam + P["linear_flow"]["ridge"]
    md = ((q @ par["precision"]) * q).sum(1)
    np.testing.assert_allclose(power @ (1. / rates), md, rtol=1e-9, atol=1e-9)
    out = dict(md_signed=md, pca=power[:, T["width"]:].sum(1), pca8=power[:, 8:].sum(1))
    for i in range(1, N+1):
        t = P["linear_flow"]["terminal"] * (i / N) / lam[0]
        out[f"linear_{i:02}"] = power @ np.exp(-2. * t * lam)
        out[f"energy_{i:02}"] = power @ (-np.expm1(-2. * t * rates) / rates)
    return out


@torch.no_grad()
def score(nets, par, signed, deep):
    q = centered(signed.astype(float), deep.astype(float), par)
    y = torch.as_tensor(q / par["rms"])
    out = dict(sparse_00=np.square(q).sum(1))
    for name, lam in (("sparse", T["threshold"]), ("smooth", 0.)):
        for j, (r, h) in enumerate(nets["multi"].path(y, N, lam), 1):
            out[f"{name}_{j:02}"] = (r * par["rms"]).square().sum(1).numpy()
            if name == "sparse" and j == N:
                nonzero = (h != 0).sum(1).numpy()
    residual, _ = next(nets["one"].path(y, 1, T["threshold"]))
    out["one_step"] = (residual * par["rms"]).square().sum(1).numpy()
    orth = np.linalg.qr(nets["multi"].matrix()[0].numpy().T, mode="reduced")[0]
    out["span"] = np.square(q - (q @ orth) @ orth.T).sum(1)
    out.update(linear(q, par))
    values = np.column_stack(list(out.values()))
    check(np.isfinite(values).all(), "invalid dynamics")
    return list(out), values, nonzero
