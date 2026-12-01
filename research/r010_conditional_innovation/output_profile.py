"""主模型正常类别输出模式；作为低置信度插值接受区的简单对照。"""
import torch
from torch import nn


class NormalOutputProfile(nn.Module):
    def __init__(self,classes=10,shrinkage=.1):
        super().__init__();self.classes=classes;self.shrinkage=shrinkage
        self.register_buffer('means',torch.zeros(classes,classes));self.register_buffer('precision',torch.eye(classes))
    @torch.no_grad()
    def fit(self,logits):
        values=logits.cpu().double();labels=values.argmax(1)
        if any((labels==c).sum()<2 for c in range(self.classes)):raise ValueError('Normal profile needs every predicted class')
        means=torch.stack([values[labels==c].mean(0) for c in range(self.classes)])
        residual=values-means[labels];cov=residual.T@residual/(len(values)-self.classes)
        cov=(1-self.shrinkage)*cov+self.shrinkage*(cov.trace()/self.classes).clamp_min(1e-12)*torch.eye(self.classes,dtype=values.dtype)
        self.means.copy_(means);self.precision.copy_(torch.cholesky_inverse(torch.linalg.cholesky(cov)))
    def score(self,logits,classes=None):
        classes=logits.argmax(1) if classes is None else classes
        residual=logits-self.means[classes]
        return ((residual@self.precision)*residual).sum(1)/self.classes
