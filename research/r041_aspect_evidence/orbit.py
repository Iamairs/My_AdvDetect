"""Research-only paired translation features. Does not need a target label or query azimuth."""

from pathlib import Path
import numpy as np
import yaml

OPTIONS = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text("utf8"))
CENTERS = [tuple(v) for v in OPTIONS["centers"]]
RING = CENTERS[1:]
SITES = list(dict.fromkeys([(a + c, b + d) for a, b in CENTERS for c, d in CENTERS]))
OFFSETS = np.asarray([[SITES.index((a + c, b + d)) for c, d in RING] for a, b in CENTERS])
WIDE = np.asarray([SITES.index((2 * a, 2 * b)) for a, b in RING])


def flat_energy(x):
    return (x * x).mean(-1)


def response(h, z, projection, store_delta=True):
    # All dtypes are converted to float64 before subtraction to avoid a tied class flip.
    z = z.astype(float)
    h = h.astype(float)
    v = z - z.mean(axis=-1, keepdims=True)
    wh = h @ projection
    p = projection / np.maximum(np.linalg.norm(projection, axis=0), np.finfo(float).eps)
    c = len(CENTERS)
    center = z[:, :c].argmax(2)
    q = z[:, OFFSETS]
    flips = (q.argmax(3) != center[:, :, None]).all(2) & (q.mean(2).argmax(2) != center)
    d = h[:, :c] - h[:, OFFSETS].mean(2)
    residual = d @ projection
    gap = v[:, :c] - v[:, OFFSETS].mean(2)
    vals = dict(
        deep=flat_energy(residual),
        output=(gap * gap).sum(2),
        flips=flips,
        raw=flat_energy(d[:, 0]),
        unwhitened=flat_energy(d[:, 0] @ p),
        spectral_floor=flat_energy(
            d[:, 0]
            @ (
                projection
                / np.sqrt(
                    1
                    + (
                        np.linalg.norm(projection, axis=0)
                        / np.median(np.linalg.norm(projection, axis=0))
                    )
                    ** 2
                )
            )
        ),
        original=center[:, 0],
    )
    for label, idx in [
        ("radius2", WIDE),
        ("horizontal", OFFSETS[0, :2]),
        ("unilateral", OFFSETS[0, :1]),
    ]:
        a = v[:, 0] - v[:, idx].mean(1)
        vals[label + "_output"] = (a * a).sum(1)
        vals[label + "_deep"] = flat_energy(wh[:, 0] - wh[:, idx].mean(1))
    if store_delta:
        vals["delta"] = residual[:, 0].astype("float32")
    return vals


def scale(data, idx, qu):
    return {
        k: np.quantile(a[idx, 0] if a.ndim == 2 else a[idx], qu)
        for k, a in data.items()
        if k
        in [
            "deep",
            "output",
            "raw",
            "unwhitened",
            "spectral_floor",
            "pose_discount",
            "estimated_discount",
        ]
        or k.endswith(("_deep", "_output"))
    }


def score(data, idx, levels, methods=None):
    # Score peak and consensus using only the current sample. Fold units come from normal views.
    methods = OPTIONS["central_scores"] if methods is None else methods
    unit = lambda k: data[k][idx] / max(levels[k], np.finfo(float).eps)
    e, d, conflict = unit("deep"), unit("output"), data["flips"][idx]
    peak = np.maximum(e, d)

    def priority(val, conf):
        return val / (1 + val) + conf.astype(float)

    final = dict(
        standard=priority(peak[:, 0], conflict[:, 0]),
        maximum=priority(peak.max(1), conflict[:, 0]),
        moving_vote=priority(peak, conflict).max(1),
        peak_only=peak.max(1),
        center_only=e[:, 0],
        output_only=d[:, 0],
        centered_no_vote=peak[:, 0],
        three_contrast=priority(
            np.maximum.reduce([peak[:, 0], peak[:, 1], peak[:, 2]]), conflict[:, 0]
        ),
    )
    for key in ["horizontal", "unilateral", "radius2"]:
        if key in methods:
            final[key] = np.maximum(unit(key + "_deep"), unit(key + "_output"))
    for key in ["unwhitened", "raw", "spectral_floor", "pose_discount", "estimated_discount"]:
        if key in methods:
            final[key] = priority(np.maximum(unit(key), d[:, 0]), conflict[:, 0])
    return {k: final[k] for k in methods}
