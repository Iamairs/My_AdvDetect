"""弱模型置信度及简单组合对照；防止把高置信度异常误认为条件残差贡献。"""
import torch
from torch import nn
from research.r008_robust_anchor.detector import class_margin


class ConfidenceControls(nn.Module):
    names=('logit_norm_high','margin_low','margin_high','simple_confidence_max')
    def __init__(self):
        super().__init__();self.register_buffer('mean',torch.zeros(2));self.register_buffer('std',torch.ones(2))
    @torch.no_grad()
    def fit(self,logits,raw):
        values=torch.stack([raw[:,1],logits.norm(dim=1)],1)
        self.mean.copy_(values.mean(0));self.std.copy_(values.std(0,unbiased=False).clamp_min(1e-4))
    def scores(self,logits,raw,classes=None):
        classes=logits.argmax(1) if classes is None else classes
        m=class_margin(logits,classes);norm=logits.norm(dim=1)
        simple=((torch.stack([raw[:,1],norm],1)-self.mean)/self.std).amax(1)
        return {'logit_norm_high':norm,'margin_low':-m,'margin_high':m,'simple_confidence_max':simple}
