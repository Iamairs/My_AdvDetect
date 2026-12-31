"""Use the archived splits and rebase the verified checkpoint on this working tree."""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

import study as d
from advdetect.models.mstar import MstarClassifier
from advdetect.datasets.phoenix import read_display_amplitude
from advdetect.datasets.mstar_display import amplitude_to_gray


def classifier(name):
    config, version = d.inventory(name)
    parts = Path(config["checkpoint"].replace("\\", "/")).parts
    path = (d.ROOT / Path(*parts[parts.index("outputs"):])).resolve()
    assert path.is_relative_to(d.ROOT / "outputs")
    d.checked(path, version["checkpoint_sha256"])
    net = MstarClassifier(torch.load(path, map_location="cpu", weights_only=True))
    assert net.classes == d.manifest()["class_names"]
    return net.eval()


def external(ids):
    cfg = d.ROOT / "research/r041_aspect_evidence/extension.yaml"
    base = d.ROOT / yaml.safe_load(cfg.read_text(encoding="utf-8"))["external"]["root"]
    spec = d.manifest()
    rows = d.external_records()
    chips = []
    for i in ids:
        row = rows[i]
        path = base / row["group"] / "raw/test" / row["file"]
        img = read_display_amplitude(d.checked(path, row["digest"]))
        gray = amplitude_to_gray(img, spec["display_bounds"], spec["gray_representation"])
        im = Image.fromarray(np.rint(gray * 255).astype(np.uint8))
        chips.append(np.asarray(im.resize((spec["image_size"],) * 2, Image.Resampling.LANCZOS)))
    return np.stack(chips).astype(np.float32)[:, None] / 255


class GuidedReLU(nn.Module):
    def forward(self, x):
        y = torch.relu(x)
        if y.requires_grad:
            y.register_hook(lambda g: g.clamp_min(0))
        return y


def guided_copy(net):
    model = deepcopy(net)
    for module in model.modules():
        for name, child in module.named_children():
            if isinstance(child, nn.ReLU):
                setattr(module, name, GuidedReLU())
    assert not any(isinstance(m, nn.ReLU) for m in model.modules())
    return model
