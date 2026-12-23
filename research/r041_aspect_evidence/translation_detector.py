"""Five-view research detector for frozen grayscale MSTAR classifiers.

Requires no query labels, angle metadata, clean counterpart or reference images.
The binary class-change indicator is discontinuous. This is an inference API,
not a proxy gradient for evaluating an adaptive attack.
"""

import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class TranslationDetector(nn.Module):
    def __init__(self, model, tap, projection, scale, cutoff, shifts):
        super().__init__()
        if model.training:
            raise ValueError("Set the frozen classifier to eval() first")
        self.model = model
        self.tap = str(tap)
        self.shifts = tuple(tuple(int(k) for k in pair) for pair in shifts)
        if set(self.shifts) != {(0, 1), (0, -1), (1, 0), (-1, 0)} or len(self.shifts) != 4:
            raise ValueError("Expected exactly four neighboring pixels")
        if self.tap not in dict(self.model.backbone.named_modules()):
            raise ValueError("Unknown backbone tap")
        self.prefix = int(getattr(self.model.backbone, "num_prefix_tokens", 0))
        for key, value in [("projection", projection), ("scale", scale), ("cutoff", cutoff)]:
            v = torch.as_tensor(value, dtype=torch.float64)
            if not torch.isfinite(v).all():
                raise ValueError(f"Nonfinite {key}")
            self.register_buffer(key, v)
        if (
            self.projection.ndim != 2
            or self.scale.shape != (2,)
            or (self.scale <= 0).any()
            or self.cutoff.ndim
        ):
            raise ValueError("Invalid fitted parameters")
        self.eval()

    @classmethod
    def load(cls, weights, parameters, device="cpu"):
        from advdetect.models.mstar import MstarClassifier

        path = Path(weights)
        with np.load(parameters, allow_pickle=False) as state:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != str(state["checkpoint"]):
                    raise ValueError("Wrong classifier checkpoint for this detector")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = MstarClassifier(payload).eval().requires_grad_(False)
            det = cls(
                model,
                state["tap"],
                state["projection"],
                state["scale"],
                state["cutoff"],
                state["shifts"],
            )
        return det.to(device)

    def _features(self, x):
        # Retain propagation through the continuous statistics; never detach user activations.
        values = []

        def capture(module, args, out):
            if out.ndim == 3:
                h = out[:, self.prefix :].mean(1)
            elif out.ndim == 4:
                h = out.flatten(2).mean(2)
            elif out.ndim == 2:
                h = out
            else:
                raise ValueError("Expected a spatial map, token array or feature vector")
            values.append(h)

        handle = self.model.backbone.get_submodule(self.tap).register_forward_hook(capture)
        try:
            logits = self.model(x)
        finally:
            handle.remove()
        if len(values) != 1:
            raise RuntimeError("The expected layer must run exactly once")
        return values[0], logits

    def measure(self, x, packed=False):
        if self.model.training:
            raise ValueError("Detector requires eval()")
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128) or not x.is_floating_point():
            raise ValueError("Input must be a floating-point B x 1 x 128 x 128 tensor")
        y = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = [x] + [
            y[:, :, 1 + r : 129 + r, 1 + c : 129 + c].contiguous() for r, c in self.shifts
        ]
        if packed:
            h, z = self._features(torch.cat(views, 0))
            h, z = h.reshape(5, len(x), -1), z.reshape(5, len(x), -1)
        else:
            blocks = [self._features(v) for v in views]
            h, z = (torch.stack(b) for b in zip(*blocks))
        # The PCA centering offset cancels in the symmetric difference.
        h = h.double()
        z = z.double()
        latent = (h[0] - h[1:].mean(0)) @ self.projection
        centered = z - z.mean(-1, keepdim=True)
        response = centered[0] - centered[1:].mean(0)
        magnitude = torch.stack([latent.square().mean(1), response.square().sum(1)], 1)
        winner = z[0].argmax(1)
        conflict = (z[1:].argmax(2) != winner).all(0) & (z[1:].mean(0).argmax(1) != winner)
        return z[0], magnitude, conflict

    def forward(self, x, packed=False):
        logits, mag, conflict = self.measure(x, packed)
        continuous = (mag / self.scale).amax(1)
        score = continuous / (1 + continuous) + conflict.to(continuous)
        return {
            "logits": logits,
            "score": score,
            "alarm": score > self.cutoff,
            "deep": mag[:, 0],
            "decision": mag[:, 1],
            "conflict": conflict,
        }

    @torch.inference_mode()
    def predict(self, x, packed=False):
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("The classifier expects finite inputs in [0,1]")
        return self(x, packed=packed)
