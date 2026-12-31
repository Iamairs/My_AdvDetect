"""Shared feature geometry. Only normal archives are opened for fitting."""
import csv
import hashlib
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
for path, sha in P["bind"].items():
    if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != sha:
        raise ValueError(path)
sys.path[:0] = [str(HERE.parent / k) for k in ("r084_feature_flow", "r085_velocity_distribution")]
import common84 as base
from common84 import np, torch, nn, check, digest, read, write, S, calibrate, indices

T, C = P["train"], P["inference"]
W, DIMS = P["feature"]["width"], P["prefixes"]
torch.set_num_threads(T["threads"])


def signature(*more):
    return {p: digest(HERE / p) for p in ("common87.py", "protocol.yaml", "fit87.py", *more)}


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        h, d = T["hidden"], DIMS[-1]
        self.encoder = nn.Sequential(nn.Linear(W, h), nn.SiLU(), nn.Linear(h, d))
        self.decoder = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, W))
        keep = torch.arange(d)[None] < torch.tensor(DIMS)[:, None]
        self.register_buffer("keep", keep)

    def forward(self, x, *, full=False, order=None):
        mask = self.keep[-1:] if full else self.keep
        if order is not None:
            # Change the order in which coordinates are revealed, not the decoder weights.
            mask = mask[:, torch.argsort(order)]
        return self.decoder(self.encoder(x).unsqueeze(1) * mask)


def coordinates(x, par):
    return (x.astype(float) - par["center"]) / par["scale"]


def trained():
    info = read(OUT / "fit.json")
    check(info["code"] == signature(), "fit code")
    for file, sha in info["files"].items():
        check(digest(OUT / file) == sha, file)
    nets = {}
    for v in T["variants"]:
        net = Codec()
        net.load_state_dict(torch.load(OUT / (v+".pt"), map_location="cpu", weights_only=True))
        nets[v] = net.eval().requires_grad_(False).double()
    with np.load(OUT / "params.npz", allow_pickle=False) as f:
        return nets, dict(f), info
