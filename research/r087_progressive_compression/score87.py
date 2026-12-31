"""An input's reference class is always the frozen head's winner on its uncompressed feature."""
from common87 import (np, torch, T, C, W, DIMS, P, check, coordinates)

VARIANTS = [*T["variants"], "pca", "shuffle"]
MEASURES = ("gap", "late", "logits", "feature", "shape", "common", "cov")
SCORES = ([v+"_"+m for v in VARIANTS for m in MEASURES] +
          [f"{v}_{m}_{d}" for v in ("ordered", "pca") for m in ("gap", "logits", "feature")
           for d in DIMS] + ["full_feature_256", "full_gap_256", "margin", "md_deep", "md_signed"])


def support(logits, cls):
    """Difference to the maximum over all non-reference classes, which can itself change."""
    ids = np.broadcast_to(cls[:, None, None], (*logits.shape[:2], 1))
    winner = np.take_along_axis(logits, ids, axis=2)[..., 0]
    others = logits.copy()
    np.put_along_axis(others, ids, -np.inf, axis=2)
    return winner - others.max(2)


def pca_path(x, basis):
    coeff = x @ basis
    return np.stack([coeff[:, :k] @ basis[:, :k].T for k in DIMS], axis=1)


@torch.no_grad()
def paths(nets, par, deep, batch=None):
    """All paths end at the original measured feature, never at a decoded surrogate."""
    x = coordinates(deep, par)
    check(x.shape == (len(x), W) and np.isfinite(x).all(), "features")
    w, b = par["weight"], par["bias"]
    z = deep.astype(float) @ w.T + b
    y = z.argmax(1)
    order = torch.from_numpy(par["order"])
    out = dict(z=z, pred=y, gap=support(z[:, None], y)[:, 0])
    a = torch.from_numpy(x)
    for v in VARIANTS:
        if v == "pca":
            rec = pca_path(x, par["pca"])
        else:
            net = nets["ordered" if v == "shuffle" else v]
            perm = order if v == "shuffle" else None
            rec = np.concatenate([net(xx, order=perm).numpy() for xx in a.split(batch or C["batch"])])
        error = rec - x[:, None]
        step_z = z[:, None] + (error * par["scale"]) @ w.T
        delta = step_z - z[:, None]
        out[v+"_pred"] = step_z.argmax(-1)
        out[v+"_delta"] = out["gap"][:, None] - support(step_z, y)
        out[v+"_logits"] = ((delta - delta.mean(2, keepdims=True))**2).mean(2)
        out[v+"_feature"] = (error**2).mean(2)
        if v in ("ordered", "pca"):
            out[v+"_z"] = step_z
    for k in ("feature", "logits", "delta", "pred"):
        np.testing.assert_allclose(out["ordered_"+k][:, -1], out["shuffle_"+k][:, -1], atol=1e-12)
    return out


def dev_units(raw):
    scales = {}
    for v in VARIANTS:
        diff = raw[v+"_delta"]
        mse = (diff**2).mean(0)
        for k in ("feature", "logits"):
            scales[v+"_"+k] = raw[v+"_"+k].mean(0)
        scales[v+"_gap"] = mse
        x = diff / np.sqrt(mse)
        scales[v+"_center"] = x.mean(0)
        scales[v+"_precision"] = np.linalg.inv(np.cov(x.T)+C["cov_ridge"]*np.eye(len(DIMS)))
    check(all(np.isfinite(x).all() for x in scales.values()), "dev units")
    return scales


def values(raw, par, scales, deep, signed):
    vals = {"margin": -raw["gap"]}
    for v in VARIANTS:
        e = raw[v+"_delta"] / np.sqrt(scales[v+"_gap"])
        vals[v+"_late"] = e.mean(1)
        vals[v+"_common"] = e.mean(1)**2
        vals[v+"_shape"] = e.var(1)
        u = e - scales[v+"_center"]
        vals[v+"_cov"] = ((u @ scales[v+"_precision"])*u).sum(1)
        for m in ("gap", "logits", "feature"):
            key = v+"_"+m
            signal = e**2 if m == "gap" else raw[key] / scales[key]
            vals[key] = signal.mean(1)
            for j, d in enumerate(DIMS):
                if key+"_"+str(d) in SCORES:
                    vals[key+"_"+str(d)] = signal[:, j]
        np.testing.assert_allclose(vals[v+"_gap"], vals[v+"_common"] + vals[v+"_shape"], atol=1e-12)
    for key, a in (("deep", deep), ("signed", signed)):
        x = (a.astype(float) - par[key+"_mu"]) / par[key+"_sd"]
        residual = x - par[key+"_means"][raw["pred"]]
        vals["md_"+key] = ((residual @ par[key+"_inv"]) * residual).sum(1)
    check(set(vals) == set(SCORES) and SCORES[0] == P["primary"], "score list")
    table = np.column_stack([vals[k] for k in SCORES])
    check(np.isfinite(table).all(), "non-finite score")
    return table


def score(nets, par, scales, deep, signed):
    raw = paths(nets, par, deep)
    raw["values"] = values(raw, par, scales, deep, signed)
    return raw
