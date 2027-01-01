"""A normal-only phase-speed field on conjugate pairs of a real amplitude image."""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "r093_activation_integration"))
import integrate93 as inputs
from integrate93 import (np, torch, check, read, write, digest, save, old, archive, paced,
                         prior, flow, normal, validate, calibrate, load_scores, hash_array, FIELDS)

P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT, T, B, DEV = ROOT/P["output"], P["train"], P["band"], P["device"]
N = P["steps"]
check(P["reference"] == inputs.P["reference"] and sorted(P["permutation"]) == list(range(1,N+1)), "scope")


def signature(final=False):
    files = [HERE/x for x in ("protocol.yaml", "phase97.py", "fit97.py")]
    if final:
        files += [HERE/"run97.py", HERE/"score97.py"]
    files += [prior.HERE/"inputs91.py", prior.HERE/"report91.py", inputs.HERE/"integrate93.py"]
    return {str(k.relative_to(ROOT)): digest(k) for k in files}


def prepare():
    _, stats, _ = flow.trained()
    return {f"{base}_{s}": stats[f"{base}_{s}"] for base in ("deep", "signed")
            for s in ("mu", "sd", "inv", "means")}


def tensor(x):
    return torch.as_tensor(x, device=DEV, dtype=torch.float32)


def spectrum(x):
    return torch.fft.fft2(x, norm="ortho")


def transform(z, phase):
    return torch.fft.ifft2(z * torch.polar(torch.ones_like(phase), phase), norm="ortho").real


def power_map(x):
    power = torch.zeros(x.shape[-2:], device=DEV, dtype=torch.float64)
    for b in torch.from_numpy(x).split(64):
        power += spectrum(b.to(DEV)).abs().square().sum((0, 1), dtype=torch.float64)
    return (power/(len(x)*power.numel())).float()


class Speed(torch.nn.Module):
    """Choose a shared angular speed, fixing mean squared excursion before clipping."""
    def __init__(self, power):
        super().__init__()
        f = torch.fft.fftfreq(128, device=DEV)*2
        u, v = torch.meshgrid(f, f, indexing="ij")
        r = torch.hypot(u, v)
        active = (r >= B["minimum"]) & (u.abs() < 1) & (v.abs() < 1)
        self.direction = torch.where(u == 0, v.sign(), u.sign())*active
        self.f = torch.stack((u.abs(), v.abs(), u*v, r), -1)
        self.initial = B["fixed_slope"]*(r-1)
        self.weights = 2*power*active/(B["target255"]/255.)**2
        check(self.weights.sum().item() > 1, "excess phase budget")
        w, nn = T["width"], torch.nn
        self.net = nn.Sequential(nn.Linear(4, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
                                 nn.Linear(w, 1, bias=False)).to(DEV)
        nn.init.zeros_(self.net[-1].weight)

    def forward(self):
        logits = self.initial + T["max_correction"] * self.net(self.f)[..., 0].tanh()
        # b solves sum(w_i * sigmoid(logit_i+b)) = 1. Its gradient follows implicitly.
        with torch.no_grad():
            low, high = tensor(-40.), tensor(40.)
            for _ in range(26):
                b = (low+high)*.5
                under = (self.weights*torch.sigmoid(logits+b)).sum() < 1
                low, high = torch.where(under,b,low), torch.where(under,high,b)
            s = torch.sigmoid(logits+b)
            gradient = self.weights*s*(1-s)
            gradient = gradient/gradient.sum()
        bias = b - (gradient*(logits-logits.detach())).sum()
        chord = torch.sigmoid(logits+bias)
        return self.direction*2*torch.asin((0.5*chord).sqrt())


def features(circuit, x):
    return circuit.path(circuit.stem(x), "full")
