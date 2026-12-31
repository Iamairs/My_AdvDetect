"""Normal-only fitting. Inference receives the two feature vectors and the frozen head only."""
import csv
import hashlib
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
BASE = ROOT / P["baseline"]
OUT = ROOT / P["output"]
for name, sha in P["bind"].items():
    if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != sha:
        raise ValueError(name)
sys.path.insert(0, str(BASE))
import common84 as base
from common84 import np, torch, nn, check, read, write, digest, S, calibrate, indices, endpoints
from calibrate84 import frozen as previous
from score84 import components

T, H, F = (P[k] for k in ("train", "difficulty", "transport"))
W, K = P["feature"]["width"], P["feature"]["classes"]
TS = np.array(F["times"])
torch.set_num_threads(T["threads"])


def signature(*extra):
    return {k: digest(HERE / k) for k in ("protocol.yaml", "common85.py", "fit85.py", *extra)}


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pairs(seed):
    # Shared across samples to keep the score a deterministic single-image function.
    return np.random.default_rng(seed).standard_normal(W)


def displacement(a, b, par):
    return (b - a - par["mu"]) / par["sd"]


class ErrorScale(nn.Module):
    """Log of conditional expected error, with one output per original loss."""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(W, H["hidden"]), nn.Tanh(), nn.Linear(H["hidden"], 2))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        return self.f(x)


class Transport(nn.Module):
    """x-prediction. A null category token is used when class information is dropped."""
    def __init__(self):
        super().__init__()
        h, d = F["hidden"], F["time_hidden"]
        self.inp = nn.Linear(W, h)
        self.film = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, 2*h))
        self.category = nn.Embedding(K+1, h)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(h, W))

    def forward(self, z, t, label):
        gain, bias = self.film(2*t - 1).chunk(2, dim=-1)
        return self.out(self.inp(z) * (1 + gain) + bias + self.category(label))


@torch.no_grad()
def original(nets, par, a, b):
    v = (b - a)[:, None, :]
    grid = np.broadcast_to(base.TIMES[None, :, None], (len(a), len(base.TIMES), 1)).copy()
    f = torch.from_numpy(base.norm_state(a[:, None] + grid*v, par))
    pred = nets["flow"](f, torch.from_numpy(grid)).numpy()
    m, c, _, _ = components(pred, v)
    return np.column_stack((m.mean(1), c.mean(1))), pred-v


def trained():
    info = read(OUT / "fit.json")
    check(info["code"] == signature() and info["prior"] == digest(base.OUT / "lock.json"), "fit")
    for k, sha in info["files"].items():
        check(digest(OUT / k) == sha, k)
    nets = {}
    for key, cls in (("scale", ErrorScale), ("transport", Transport)):
        n = cls()
        n.load_state_dict(torch.load(OUT/(key+".pt"), weights_only=True, map_location="cpu"))
        nets[key] = n.eval().double().requires_grad_(False)
    with np.load(OUT/"params.npz", allow_pickle=False) as f:
        return nets, dict(f), info
