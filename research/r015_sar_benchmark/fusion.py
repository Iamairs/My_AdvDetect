"""Normal-only piecewise rank calibration with nonflat tails and exact gradients."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class LinearRank(nn.Module):
    def __init__(self,values):
        super().__init__()
        unique,counts=torch.unique(values.detach().float().cpu(),sorted=True,return_counts=True)
        ranks=(counts.cumsum(0)-counts/2)/len(values)
        if len(unique)==1:
            # Fully tied scores supply no empirical scale; explicit fixed unit.
            unique=torch.stack([unique[0]-1,unique[0]+1])
            ranks=torch.tensor([.25,.75])
        self.register_buffer('knots',unique)
        self.register_buffer('ranks',ranks)

    def forward(self,values):
        knots=self.knots.to(values);ranks=self.ranks.to(values)
        # Only the interval identity is discrete. The interpolation uses the
        # real input score and is its actual piecewise-linear derivative.
        index=torch.searchsorted(knots,values.detach().contiguous(),right=True).sub(1).clamp(0,len(knots)-2)
        slope=(ranks[index+1]-ranks[index])/(knots[index+1]-knots[index])
        # Extrapolate rather than clipping to [0,1], preserving tail gradients.
        return ranks[index]+(values-knots[index])*slope


class CSRDQuantileFusion(nn.Module):
    def __init__(self,base,anchor,normal_csrd,normal_confidence):
        super().__init__()
        self.base,self.anchor,self.model=base,anchor,base.model
        self.csrd_rank=LinearRank(normal_csrd)
        self.confidence_rank=LinearRank(normal_confidence)

    def forward(self,images):
        logits,base_score=self.base(images)
        category=logits.argmax(1).detach()
        nll=-F.log_softmax(self.anchor(images),dim=1).gather(1,category[:,None]).squeeze(1)
        combined=torch.maximum(self.csrd_rank(base_score),self.confidence_rank(nll))
        return logits,combined

    @property
    def detector(self):
        return self.base.detector

    @property
    def config(self):
        return self.base.config

    @property
    def last_gap(self):
        return self.base.last_gap

    def details(self,images):
        logits,score=self(images)
        _,_,residuals,weights,gap=self.base.details(images)
        return logits,score,residuals,weights,gap
