"""只用普通开发图，检验原版第六种干预在小块内和小块间的自由度。"""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fit073 import ORIG, SEEDS, clean_fit, fitted, stamp
from ops073 import base as b, C, T, OUT
from fit071 import learned
from probes071 import plans, rotated
from stages071 import pack


def gradients(net, x):
    v = x.detach().requires_grad_(True)
    z = b.centered(net(v))
    # Each image is processed independently in evaluation mode. No labels.
    g = []
    for j in range(z.shape[1]):
        grad = torch.autograd.grad(z[:, j].sum(), v, retain_graph=j + 1 < z.shape[1])[0]
        g.append(F.pixel_unshuffle(grad, 2))
    return torch.stack(g, 1)


@torch.no_grad()
def measure(net, x, g, original_z, original_maps, y):
    d = F.pixel_unshuffle((y - x[:, None]).flatten(0, 1), 2).unflatten(0, (len(x), -1))
    pieces = torch.einsum("bcjhw,bvjhw->bcvhw", g, d)
    local = pieces.square().flatten(1).sum(1)
    linear = pieces.sum((-1, -2))
    dz, maps = b.view_features(net, y, maps=True)
    actual = (dz - original_z[:, None]).transpose(1, 2)

    def sq(t):
        return t.square().flatten(1).sum(1)

    return dict(
        local=local,
        linear=sq(linear),
        finite=sq(actual),
        remainder=sq(actual - linear),
        maps=(maps - original_maps[:, None]).square().mean((1, 2)),
        cos=F.cosine_similarity(linear.flatten(1), actual.flatten(1), dim=1),
        movement=d.square().flatten(1).mean(1),
    )


def main():
    b.setup(SEEDS[0])
    fitted(SEEDS[0])
    d = b.source_data()
    pace = d.Pace()
    net = b.checked_model()
    model = learned(ORIG, "invariant")
    cfg = C["original"]
    dev = clean_fit(d)[1][: cfg["dev_examples"]]
    random = plans(b.DEV)["invariant"]
    rng = torch.Generator(device=b.DEV).manual_seed(cfg["sign_seed"])
    signs = torch.randint(2, (cfg["repeat"], 1, 1, 64, 64), generator=rng, device=b.DEV)
    signs = (
        F.interpolate(signs.float().flatten(0, 1), scale_factor=2, mode="nearest").unflatten(
            0, (cfg["repeat"], 1)
        )
        * 2
        - 1
    )
    parts = []
    for x in dev.split(T["batch"]):
        with b.paced(pace):
            grads = gradients(net, x)
            with torch.no_grad():
                z, maps = b.net_features(net, x, maps=True)
                trained = model(x)
                variants = dict(learned=trained, random=rotated(x, random))
                for k, sign in enumerate(signs):
                    u = x[:, None] + (trained - x[:, None]) * sign
                    b.check(u.min() >= -1e-6 and u.max() <= 1 + 1e-6, "bounds on sign intervention")
                    variants[f"flip{k}"] = u.clamp(0, 1)
            row = {}
            for name, y in variants.items():
                m = measure(net, x, grads, z, maps, y)
                row.update({name + "_" + k: v.cpu().numpy() for k, v in m.items()})
            parts.append(row)
    vals = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    stats = {}
    for name in variants:
        take = {k: vals[name + "_" + k] for k in m}
        for key in ("local", "movement"):
            np.testing.assert_allclose(take[key], vals["learned_" + key], rtol=1e-5, atol=1e-10)
        r = {k: float(t.mean()) for k, t in take.items()}
        r["max_relative_local_error"] = float(np.max(np.abs(take["local"] / vals["learned_local"] - 1)))
        r["cross_over_local"] = r["linear"] / r["local"] - 1
        stats[name] = r
        print(name, r, flush=True)
    pack(
        OUT / "mechanism.npz",
        vals,
        dict(
            n=len(dev),
            pixels=b.hash_array(dev.cpu().numpy()),
            seed=ORIG,
            params=cfg,
            script=b.digest(Path(__file__)),
            stats=stats,
        ),
    )
    print(stamp(), "verified", len(dev), pace.maximum)


if __name__ == "__main__":
    main()
