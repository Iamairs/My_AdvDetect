"""Explicit two-network CSRD optimization: robust reference encoder.

The original classifier and its decisions are unchanged. Reference features come
from a separately adversarially fine-tuned ResNet18; input gradients traverse both.
"""
from research.r002_shared_reference import SharedReferenceDetector
from torch import nn
from torch.nn import functional as F
from .core import CSRDAdapter


class AnchoredBank(SharedReferenceDetector):
    def __init__(self, anchor, primary, config, device):
        super().__init__(anchor,config,device)
        self.primary=primary

    def features(self,images):
        _,features=super().features(images)
        return self.primary(images),features


class RobustAnchoredCSRD(CSRDAdapter):
    def __init__(self,primary,anchor,config,device):
        super().__init__(primary,config,device)
        self.anchor=anchor
        self.detector=AnchoredBank(anchor,primary,config,device)


class RobustReferenceConfidence(nn.Module):
    """Same two networks without QP: how much does the anchor support primary?"""
    def __init__(self,primary,anchor):
        super().__init__()
        self.model,self.anchor=primary,anchor

    def forward(self,images):
        logits=self.model(images)
        category=logits.argmax(1).detach()
        anchor_logits=self.anchor(images)
        score=-F.log_softmax(anchor_logits,dim=1).gather(1,category[:,None]).squeeze(1)
        return logits,score
