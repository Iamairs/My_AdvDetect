"""冻结分类器的鲁棒参照间隔与输出幅度组合，所有输入梯度均保留。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ReferenceConfidenceDetector(nn.Module):
    """接收两个已加载网络；拟合状态和资产身份由独立导出入口管理。"""

    fitted_names = ("feature_mean", "feature_std", "coefficient", "logit_mean",
                    "component_mean", "component_std")

    def __init__(self, model, reference, dimension=512, classes=10, feature_module="linear"):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.reference = reference.eval().requires_grad_(False)
        self.dimension, self.classes, self.feature_module = dimension, classes, feature_module
        reference.get_submodule(feature_module)
        for name, value in {
            "feature_mean": torch.zeros(dimension), "feature_std": torch.ones(dimension),
            "coefficient": torch.zeros(dimension, classes), "logit_mean": torch.zeros(classes),
            "component_mean": torch.zeros(2), "component_std": torch.ones(2),
        }.items():
            self.register_buffer(name, value)
        self.eval()

    def details(self, images, classes=None):
        captured = []
        handle = self.reference.get_submodule(self.feature_module).register_forward_pre_hook(
            lambda _module, args: captured.append(args[0]))
        try:
            self.reference(images)
        finally:
            handle.remove()
        if len(captured) != 1 or captured[0].shape != (len(images), self.dimension):
            raise ValueError("Expected one reference feature of the frozen dimension")
        logits = self.model(images)
        predicted = ((captured[0] - self.feature_mean) / self.feature_std) @ self.coefficient + self.logit_mean
        classes = logits.argmax(1) if classes is None else classes
        selected = predicted.gather(1, classes[:, None]).squeeze(1)
        other = predicted.masked_fill(F.one_hot(classes, self.classes).bool(), -torch.inf).amax(1)
        components = torch.stack([other - selected, logits.norm(dim=1)], 1)
        score = ((components - self.component_mean) / self.component_std).amax(1)
        return {"logits": logits, "reference_logits": predicted, "components": components, "score": score}

    def score(self, images, classes=None):
        return self.details(images, classes)["score"]

    @torch.no_grad()
    def fit_cached(self, features, logits, ridge=0.01):
        """仅正常训练特征拟合；校准数据不得传入此接口。"""
        if ridge <= 0 or features.shape != (len(logits), self.dimension) or logits.shape != (len(logits), self.classes) or len(logits) < 2:
            raise ValueError("Invalid normal fit shapes or ridge")
        if not torch.isfinite(features).all() or not torch.isfinite(logits).all():
            raise ValueError("Nonfinite normal fit data")
        x = features.detach().cpu().double(); y = logits.detach().cpu().double()
        mean = x.mean(0); std = x.std(0, unbiased=False).clamp_min(1e-5)
        center = y.mean(0); design = (x - mean) / std
        gram = design.T @ design + float(ridge) * len(x) * torch.eye(self.dimension, dtype=x.dtype)
        coefficient = torch.linalg.solve(gram, design.T @ (y - center))
        for name, value in (("feature_mean", mean), ("feature_std", std),
                            ("coefficient", coefficient), ("logit_mean", center)):
            getattr(self, name).copy_(value)
        z = features.to(self.coefficient); weak = logits.to(self.coefficient)
        predicted = ((z - self.feature_mean) / self.feature_std) @ self.coefficient + self.logit_mean
        classes = weak.argmax(1)
        selected = predicted.gather(1, classes[:, None]).squeeze(1)
        other = predicted.masked_fill(F.one_hot(classes, self.classes).bool(), -torch.inf).amax(1)
        components = torch.stack([other - selected, weak.norm(dim=1)], 1)
        self.component_mean.copy_(components.mean(0))
        self.component_std.copy_(components.std(0, unbiased=False).clamp_min(1e-4))

    def state(self):
        return {"dimension": self.dimension, "classes": self.classes, "feature_module": self.feature_module,
                "buffers": {name: getattr(self, name).detach().cpu().clone() for name in self.fitted_names}}

    @torch.no_grad()
    def restore(self, state):
        for name in ("dimension", "classes", "feature_module"):
            if state[name] != getattr(self, name):
                raise ValueError("Frozen reference configuration differs: " + name)
        if set(state["buffers"]) != set(self.fitted_names):
            raise ValueError("Missing or unknown fitted buffers")
        for name, value in state["buffers"].items():
            destination = getattr(self, name)
            if value.shape != destination.shape or not torch.isfinite(value).all():
                raise ValueError("Invalid fitted buffer: " + name)
            if name.endswith("std") and not (value > 0).all():
                raise ValueError("Nonpositive fitted scale: " + name)
        for name, value in state["buffers"].items():
            getattr(self, name).copy_(value)
