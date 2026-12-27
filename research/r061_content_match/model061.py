"""The only test-time input to this detector is a single amplitude channel."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import yaml

CFG = yaml.safe_load(Path(__file__).with_name("network.yaml").read_text(encoding="utf-8"))
S, N, T, E = (CFG[k] for k in ("split","net","train","eval"))


def haar(x):
    a,b,c,d = F.pixel_unshuffle(x,2).chunk(4,1)
    lo = (a+b+c+d)*0.25
    hi = torch.cat((a-b+c-d, a+b-c-d, a-b-c+d),1)*0.5
    return (lo-N["mean"])/N["std"], hi/N["detail_scale"]


class ImageScore(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in N["branches"]:
            raise ValueError(mode)
        self.conditional = mode=="conditional"
        c,h = N["width"], N["inner"]
        self.context = nn.Conv2d(1,c,3,padding=1)
        self.detail = nn.Conv2d(3,c,3,padding=1,bias=False)
        self.head = nn.Sequential(
            nn.SiLU(), nn.Conv2d(c,h,3,2,1),
            nn.SiLU(), nn.Conv2d(h,h,3,2,1),
            nn.SiLU(), nn.Conv2d(h,h,3,padding=1),
            nn.SiLU(), nn.Conv2d(h,1,1),
        )

    def forward(self, x):
        low, high = haar(x)
        g = self.context(low)
        h = self.detail(high)
        # g modulates each channel's 3x3 high-pass filter at each site. No peer image enters.
        if self.conditional:
            h = h*(1+g.tanh())
        return self.head(g+h).mean((1,2,3))


def objective(scores, weight):
    # Columns: two normal, two random nuisance, two original positives, four strict cells.
    neg, pos, four = scores.split((4,2,4),1)
    bce = (F.softplus(neg).mean()+F.softplus(-pos).mean())/2
    contrast = four[:,:2].mean(1)-four[:,2:].mean(1)
    rank = F.softplus(-contrast).mean()
    return bce+weight*rank, torch.stack([bce,rank,(contrast>0).float().mean()]).detach()
