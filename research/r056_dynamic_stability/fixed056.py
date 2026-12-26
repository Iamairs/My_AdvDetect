"""Exact fixed-mask control, avoiding nine redundant forward passes per image.

If M is kept fixed then M*x_t == M*x_0, so the next repair receives the very same pair.
'fixed' features are the repeated first observation; full inference remains available in
capture056.py and is checked on fresh samples by the independent audit.
"""

import numpy as np

from base056 import reader, read, digest, HERE, check
from capture056 import E, I, get, path, binding


def propagate(a):
    arrays = {**a}
    for k in ("features", "holes", "coverage", "logits"):
        check(a[k].shape[1] == I["loops"], "unexpected step count")
        arrays[k] = np.repeat(a[k][:, :1], I["loops"], axis=1)
    return arrays


def run():
    d = reader()
    for tag in E["disruption"]["tags"]:
        src = path("signed", tag)
        dst = path("fixed", tag)
        if not src.with_suffix(".json").exists():
            continue
        if dst.exists() and dst.with_suffix(".json").exists():
            get("fixed", tag)
            continue
        rec = read(src.with_suffix(".json"))
        out = propagate(get("signed", tag))
        doc = dict(
            **binding("fixed", tag),
            derived_by=digest(HERE / "fixed056.py"),
            from_signed=rec["sha256"],
            n=rec["n"],
            pixels=rec["pixels"],
            changed=rec["changed"],
            success=rec["success"],
            min_holes=float(out["holes"].min()),
            max_holes=float(out["holes"].max()),
            computation="deterministic fixed-mask identity; repeat signed observation at t=1",
        )
        d.store_pack(dst, out, doc)
        print(tag, rec["n"])


if __name__ == "__main__":
    run()
