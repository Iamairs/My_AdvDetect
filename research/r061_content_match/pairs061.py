"""Four cells are always Aa, Bb, Ab, Ba. No classifier in the pairing or control generation."""
import numpy as np


def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=(1, 2, 3)))


def match(labels, brightness, scale, cfg):
    floor = cfg["rms_floor"]
    feat = np.column_stack([np.log(np.maximum(brightness, floor))/cfg["brightness_scale"],
                            np.log(np.maximum(scale, floor))/cfg["rms_scale"]])
    result = []
    for cls in np.unique(labels):
        ids = np.flatnonzero(labels == cls)
        while len(ids) >= 2:
            i, j = np.triu_indices(len(ids), 1)
            best = np.argmin(((feat[ids[i]] - feat[ids[j]])**2).sum(1))
            a, b = i[best], j[best]
            result.append((ids[a], ids[b]))
            ids = np.delete(ids, [a, b])
    return np.asarray(result, dtype=int).reshape(-1, 2)


def noise(x, target, name, rng, cfg):
    g = rng.normal(size=x.shape)
    if name == "multiplicative":
        g *= x
    elif name != "additive":
        raise ValueError(name)

    def render(k):
        return np.clip(x + g*k[:, None, None, None], 0, 1).astype(np.float32)

    lo = np.zeros(len(x))
    hi = 4*target/np.maximum(rms(g), cfg["rms_floor"])
    if np.any(rms(render(hi)-x) < target):
        raise ValueError("desired RMS cannot be achieved within the bracket")
    for _ in range(cfg["bisection"]):
        mid = (lo+hi)/2
        small = rms(render(mid)-x) < target
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    y = render((lo+hi)/2)
    np.testing.assert_allclose(rms(y-x), target, rtol=0, atol=cfg["noise_atol"])
    return y


def cells(x, y, pairs, strict):
    # An exact difference of the stored float32 values avoids a second rounding of the native input.
    a, b = pairs.T
    base = x[np.stack([a,b,a,b], axis=1)]
    delta = y.astype(float)-x.astype(float)
    full = base + delta[np.stack([a,b,b,a], axis=1)]
    rendered = np.clip(full, 0, 1).astype(np.float32)
    if not np.array_equal(rendered[:, :2], y[pairs]):
        raise ValueError("native combination changed")
    interior = ((rendered > 0) & (rendered < 1)).all(1, keepdims=True)
    if strict:
        rendered = np.where(interior, rendered, base)
    amount = rms((rendered-base).reshape(-1,*x.shape[1:])).reshape(-1,4)
    denom = rms(delta[pairs.ravel()]).reshape(-1,2)
    keep = (amount[:, :2]/np.where(denom>0,denom,np.nan))**2
    return rendered, dict(rms=amount, energy=keep, inside=interior.mean((1,2,3,4)),
                          clamped=((full < 0)|(full > 1)).mean((2,3,4)),
                          boundary=((rendered==0)|(rendered==1)).mean((2,3,4)))


def contrast(s):
    if s.shape[-1] != 4:
        raise ValueError(s.shape)
    return s[..., :2].sum(-1)-s[..., 2:].sum(-1)


def win(s):
    return (1+np.sign(contrast(s)))/2


def interval(v, draws, level):
    p = (1-level)/2
    return np.quantile(v[draws].mean(1), [p,1-p]).tolist()
