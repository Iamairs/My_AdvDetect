"""An equivalent-acceptance surrogate to audit rank-calibrated defenses."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from advdetect.optimization.simplex import simplex_value


def inverse_rank(mapping,value):
    ranks,knots=mapping.ranks,mapping.knots
    value=torch.as_tensor(value,device=ranks.device,dtype=ranks.dtype)
    index=torch.searchsorted(ranks,value.contiguous(),right=True).sub(1).clamp(0,len(ranks)-2)
    return knots[index]+(value-ranks[index])*(knots[index+1]-knots[index])/(ranks[index+1]-ranks[index])


class RawAcceptanceProxy(nn.Module):
    """Hinge both raw inequalities; final witnesses use the real rank score."""
    def __init__(self,fusion,threshold,interior_margin=1e-5):
        super().__init__()
        self.fusion,self.model=fusion,fusion.model
        mappings=[fusion.csrd_rank,fusion.confidence_rank]
        scales=torch.stack([(inverse_rank(m,.75)-inverse_rank(m,.25)).clamp_min(1e-6) for m in mappings])
        cuts=torch.stack([inverse_rank(m,threshold) for m in mappings])-float(interior_margin)*scales
        self.register_buffer('scales',scales)
        self.register_buffer('cuts',cuts)

    def forward(self,images):
        logits,raw=self.fusion.base(images)
        category=logits.argmax(1).detach()
        nll=-F.log_softmax(self.fusion.anchor(images),1).gather(1,category[:,None]).squeeze(1)
        violations=(torch.stack([raw,nll],1)-self.cuts)/self.scales
        return logits,F.relu(violations).sum(1)

    def for_classes(self,images,classes):
        # A target-conditioned branch is an explicit attack surrogate. Once
        # the classifier predicts that target it equals the deployed branch;
        # acceptance is always observed using the true argmax-based fusion.
        base=self.fusion.base
        logits,z=base.detector.features(images)
        gram,linear,constant=base.detector.objective(z,classes,return_terms=True)
        if base.qp_backend is None:
            from advdetect.optimization.simplex import FixedSimplexQP
            key=next(iter(base.detector._grams))
            base.qp_backend=FixedSimplexQP(base.detector._grams[key][0])
        raw,_,gap,_=base.qp_backend.value(gram,linear,constant,classes)
        tolerance=float(base.config.get('gap_tolerance',1e-4))
        if float(gap.max())>tolerance:
            raw,_,gap,_=simplex_value(gram,linear,constant,5000,tolerance)
            if float(gap.max())>tolerance:
                raise RuntimeError('Target-conditioned QP did not converge')
        nll=-F.log_softmax(self.fusion.anchor(images),1).gather(1,classes[:,None]).squeeze(1)
        violations=(torch.stack([raw,nll],1)-self.cuts)/self.scales
        return logits,F.relu(violations).sum(1)
