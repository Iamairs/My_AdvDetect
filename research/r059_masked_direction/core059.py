"""Small masked-direction pilot. Configuration and fixed transformations only."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT/P["output"]
N, T, D, Q = (P[k] for k in ("network", "training", "data", "measure"))
READER = ROOT/P["reader"]
for f, sha in P["bind"].items():
    if hashlib.sha256((READER/f).read_bytes()).hexdigest() != sha:
        raise ValueError(f)
sys.path.insert(0, str(READER))
from base057 import (
    DEV, INFO, check, digest, hash_array, source, read, write, load_group,
    checked_model, paced, validate,
)
from readout056 import threshold, auc, scan

check(INFO["weight"]==P["weight"] and D["fold"]==0 and P["model"]=="resnet18", "scope")
check(N["groups"]==8 and N["basis"]==10, "pilot design")


def signature(*extra):
    return {f:digest(HERE/f) for f in ("protocol.yaml","core059.py",*extra)}


def setup():
    torch.manual_seed(T["seed"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def groups(device):
    """Separate adjacent sites; every coefficient is scored exactly once."""
    y, x = torch.meshgrid(torch.arange(N["grid"], device=device),
                          torch.arange(N["grid"], device=device), indexing="ij")
    return (x%2 + 2*(y%2) + 4*((x//2+y//2)%2))


def hidden(group, pattern):
    return pattern[None, None] == group[:,None,None,None]


def haar(x):
    """Three signed contrasts per cell, after discarding the DC component."""
    a, b, c, d = F.pixel_unshuffle(x,2).chunk(4,1)
    return torch.cat([a-b+c-d, a+b-c-d, a-b-c+d],1)*0.5


def obscure(x, mask):
    # Do not mask the original feature map: remove contrast before either encoder runs.
    p = F.pixel_unshuffle(x,2)
    return F.pixel_shuffle(torch.where(mask,p.mean(1,True),p),2)


def features(visible, mask):
    """Local normalization sees only DC at the held-out sites."""
    p = F.pixel_unshuffle(visible,2)
    r = N["radius"]
    def average(a):
        return F.avg_pool2d(a.mean(1,True), 2*r+1, 1, padding=r, count_include_pad=False)
    mu = average(p)
    sd = (average(p.square())-mu.square()).clamp_min(0).sqrt()+N["floor"]
    return torch.cat([(p-mu)/sd, mask.float(), torch.log1p(mu/N["floor"]),
                      torch.log1p(sd/N["floor"])],1)


def basis(q):
    """Odd, homogeneous cubic basis includes linear functions on the unit sphere."""
    a,b,c = q.unbind(-1)
    return torch.stack([a**3,b**3,c**3,a*a*b,a*a*c,b*b*a,b*b*c,c*c*a,c*c*b,a*b*c], -1)


def estimate(coeff, directions):
    """Per-site conditional expected sign. Reversing a query reverses the response."""
    if directions.ndim == 2:
        result = coeff @ basis(directions).T
    else:
        result = (coeff.unsqueeze(-2)*basis(directions)).sum(-1)
    return result.tanh()


class ContextNet(nn.Module):
    """A shared local encoder; prediction head parameterizes the entire odd directional response."""
    def __init__(self):
        super().__init__()
        c = N["channels"]
        self.inp = nn.Conv2d(7,c,3,padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.SiLU(),nn.Conv2d(c,c,3,padding=1),
                                                   nn.SiLU(),nn.Conv2d(c,c,1))
                                     for _ in range(N["layers"])])
        self.head = nn.Sequential(nn.SiLU(),nn.Conv2d(c,N["basis"],1))

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = h+block(h)
        return self.head(h)


def queries(n, device, rng):
    return F.normalize(torch.randn(n,3,device=device,generator=rng), dim=1)


def sample(d, tag, n, seed):
    rows = d.records()[tag]
    ids = np.sort(np.random.default_rng(seed).choice(len(rows),n,replace=False))
    images = d.clean(tag)[ids]
    validate(images)
    return images, ids, sorted(set(rows[i]["parent_scene"] for i in ids))


def block_rows(h, mask):
    return h.permute(0,2,3,1)[mask[:,0]]


def linear_features(context, mask):
    # Uniform baseline with one linear map from the masked 3x3 neighboring cells.
    field = F.unfold(context[:, :4],kernel_size=3,padding=1).transpose(1,2)
    u = field[mask.flatten(1)].reshape(-1,36)
    return torch.cat((u, torch.ones_like(u[:,:1])),1)
