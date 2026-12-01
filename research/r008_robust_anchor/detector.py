"""独立鲁棒语义参照与显著统计融合；显式包含锚单独使用的基线。"""
import torch
from torch import nn
import torch.nn.functional as F


def class_margin(logits,classes):
    selected=logits.gather(1,classes[:,None]).squeeze(1)
    other=logits.masked_fill(F.one_hot(classes,logits.shape[1]).bool(),-torch.inf).amax(1)
    return selected-other


class RobustAnchorDetector(nn.Module):
    modes=('anchor_margin','fusion_max','fusion_mean')
    def __init__(self,anchor,saliency):
        super().__init__();self.anchor=anchor.eval().requires_grad_(False);self.saliency=saliency
        self.register_buffer('component_mean',torch.zeros(2))
        self.register_buffer('component_std',torch.ones(2))

    def raw(self,images,classes=None):
        track=torch.is_grad_enabled() and images.requires_grad
        logits,features=self.saliency.features(images,classes,track_input=track)
        classes=logits.argmax(1) if classes is None else classes
        auxiliary=self.anchor(images)
        a=-class_margin(auxiliary,classes)
        b=self.saliency.score_features(features,classes,'full')
        return logits,auxiliary,torch.stack([a,b],1)

    def score_from_raw(self,raw,mode):
        if mode=='anchor_margin':return raw[:,0]
        z=(raw-self.component_mean)/self.component_std
        if mode=='fusion_max':return z.amax(1)
        if mode=='fusion_mean':return z.mean(1)
        raise ValueError(mode)

    def score(self,images,classes=None,mode='fusion_max'):
        return self.score_from_raw(self.raw(images,classes)[2],mode)

    @torch.no_grad()
    def fit_scales(self,raw):
        self.component_mean.copy_(raw.mean(0));self.component_std.copy_(raw.std(0,unbiased=False).clamp_min(1e-3))
