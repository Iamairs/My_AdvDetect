"""分配正常误报预算的串联规则；固定零阈值，不再平均掉某个组件的拒绝。"""
import torch
from torch import nn


class BudgetGuard(nn.Module):
    def __init__(self,detector,anchor_threshold,saliency_threshold):
        super().__init__();self.detector=detector
        self.register_buffer('thresholds',torch.tensor([anchor_threshold,saliency_threshold],dtype=detector.component_std.dtype))
    def score_raw(self,raw):
        return ((raw-self.thresholds)/self.detector.component_std).amax(1)
    def score(self,images,classes=None):return self.score_raw(self.detector.raw(images,classes)[2])
