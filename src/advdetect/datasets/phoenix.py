"""Decode focused MSTAR Phoenix magnitude chips, with explicit image axes.

The serialized plane is row-major (NumberOfRows, NumberOfColumns).
Existing SOC MATLAB Img arrays use its transpose. Those conventions are
equivalent only when both the order AND the shape are transformed together.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

HEADER_RE = re.compile(rb"(?m)^([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
DISPLAY_LAYOUT = "native_C_rows_cols_then_transpose"


def read_header(path: Path) -> tuple[dict[str, str], int, int, int]:
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(16384)
    length = re.search(rb"(?m)^PhoenixHeaderLength\s*=\s*(\d+)", prefix)
    if length is None:
        raise ValueError(f"Missing PhoenixHeaderLength: {path}")
    header_length = int(length.group(1))
    if not 0 < header_length <= len(prefix):
        raise ValueError(f"Unsupported Phoenix header length {header_length}: {path}")
    values = {
        match.group(1).decode("ascii"): match.group(2).decode("ascii", errors="replace").strip()
        for match in HEADER_RE.finditer(prefix[:header_length])
    }
    try:
        rows = int(values["NumberOfRows"])
        cols = int(values["NumberOfColumns"])
        signal_size = int(values["PhoenixSigSize"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid or incomplete Phoenix header: {path}") from exc
    if rows < 32 or cols < 32:
        raise ValueError(f"Implausibly small MSTAR chip dimensions {rows}x{cols}: {path}")
    expected_size = header_length + rows * cols * 2 * np.dtype(">f4").itemsize
    actual_size = path.stat().st_size
    if signal_size != actual_size or expected_size != actual_size:
        raise ValueError(
            f"Unexpected chip size for {path}: header says {signal_size}, "
            f"file={actual_size}, expected two-plane float32 layout={expected_size}"
        )
    return values, rows, cols, header_length


def read_native_amplitude(path: Path) -> np.ndarray:
    """Return native (rows, cols) magnitude; never interpret the second plane."""
    _, rows, cols, offset = read_header(Path(path))
    count = rows * cols
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        payload = stream.read(count * 4)
    if len(payload) != count * 4:
        raise ValueError(f"Truncated Phoenix magnitude plane: {path}")
    image = np.frombuffer(payload, dtype=">f4").reshape(rows, cols, order="C").astype(np.float32)
    if not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError(f"Invalid Phoenix amplitude plane (nonfinite or negative): {path}")
    return image


def read_display_amplitude(path: Path) -> np.ndarray:
    """Return (cols, rows), matching independently supplied SOC MAT Img axes.

    Explicit transpose preserves historical square-chip orientation while
    correcting the stride of rectangular chips. Zero magnitude is valid.
    """
    return read_native_amplitude(path).T.copy()
