"""Frozen global display transforms for nonnegative MSTAR magnitude planes."""
from __future__ import annotations

import numpy as np


DB = "calibrated_amplitude_db"
SQRT = "sqrt_amplitude"
LINEAR = "linear_amplitude"


def amplitude_to_gray(amplitude, bounds, representation=DB):
    """Return float32 [0,1] pixels; bounds are dB or amplitude respectively."""
    amplitude = np.ascontiguousarray(amplitude, dtype=np.float32)
    if not np.isfinite(amplitude).all() or (amplitude < 0).any():
        raise ValueError("Magnitude must be finite and nonnegative")
    low, high = map(float, bounds)
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("Invalid display bounds")
    if representation == DB:
        values = 20.0 * np.log10(np.maximum(amplitude, 1e-12))
        return np.clip((values - low) / (high - low), 0.0, 1.0)
    if representation in (LINEAR, SQRT):
        if low != 0.0:
            raise ValueError(f"{representation} requires zero lower amplitude bound")
        scaled = np.clip(amplitude / high, 0.0, 1.0)
        return np.sqrt(scaled) if representation == SQRT else scaled
    raise ValueError(f"Unsupported MSTAR display representation: {representation}")
