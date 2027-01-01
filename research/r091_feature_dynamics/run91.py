"""Three frozen networks, each using its own previous state as input."""
import argparse
import time

from inputs91 import (OUT, P, S, weights, pc, flow, np, torch, check, read, write,
                      digest, signature, checked_groups, calibrate, FIELDS)

N = P["steps"]


def mse(x):
    return x.square().mean(-1)


def coding(net, p, h, c, out):
    """J at the starting point versus recomputing J at every projected step."""
    x = (h - p["deep_mean"]) / p["deep_sd"]
    y = (c - p["c3_mean"]) / p["c3_sd"]
    low = -h / p["deep_sd"]
    d, u = torch.zeros_like(x), torch.zeros_like(x)
    w, v = net[0].weight, net[2].weight

    def residual(z):
        act = net[0](z)
        s = act.sigmoid()
        return net[2](act * s) - y, s * (1. + act * (1. - s))

    r, slope = residual(x)
    base, jac = r, slope
    out["pc_00"] = mse(r)
    for i in range(1, N+1):
        d = torch.maximum(d - p["step"] * (((r @ v) * slope) @ w), low)
        u = torch.maximum(u - p["step"] * (((base @ v) * jac) @ w), low)
        r, slope = residual(x + d)
        if i == 1:
            origin = net(x) - y
        base = origin + ((u @ w.T) * jac) @ v.T
        out[f"pc_{i:02}"] = mse(r)
        out[f"pc_lin_{i:02}"] = mse(base)
        out[f"pc_shift_{i:02}"] = mse(d)
    out["pc_fraction"] = out[f"pc_{N:02}"] / out["pc_00"].clamp_min(P["denom"])


def transport(net, reg, par, a, b, out):
    """Forward integration never sees b. Reverse integration never sees a."""
    def velocity(x, t, model=net):
        return model((x - par["center"]) / par["scale"], x.new_full((len(x), 1), t))

    delta = b - a
    out["reg"] = mse(velocity(a, 0., reg) - delta)
    x, y, mean = a, b, torch.zeros_like(a)
    for i in range(1, N+1):
        t = (i-1) / N
        mean = mean + velocity(a + t*delta, t)
        x = x + velocity(x, t) / N
        y = y - velocity(y, 1.-t) / N
        out[f"flow_{i:02}"] = mse((x-a)*(N/i) - delta)
        out[f"back_{i:02}"] = mse((b-y)*(N/i) - delta)
        out[f"chord_{i:02}"] = mse(mean/i - delta)
    torch.testing.assert_close(out["flow_01"], out["chord_01"], rtol=1.e-10, atol=1.e-11)


def compress(net, par, h, out):
    mix = P["ae_feedback"]
    z = x = (h - par["center"]) / par["scale"]
    w, bias = par["weight"], par["bias"]
    logits = h @ w.T + bias
    top = logits.argmax(1)
    mask = torch.arange(logits.size(1)) == top[:, None]

    def gap(r):
        return r[mask] - r.masked_fill(mask, -torch.inf).amax(1)

    original = gap(logits)
    for i in range(1, N+1):
        rec = net(x, full=True).squeeze(1)
        x = (1. - mix)*x + mix*rec
        out[f"ae_{i:02}"] = mse((x-z)/mix)
        out[f"ae_gap_{i:02}"] = (gap((x*par["scale"] + par["center"]) @ w.T + bias) - original).square()


@torch.no_grad()
def score(models, row):
    (decoder, pcpar), (field, fmpar), (reg, _), (ae, aepar) = models
    tables = []
    for start in range(0, len(row["deep"]), P["batch"]):
        h, a, c, s = [torch.tensor(row[k][start:start+P["batch"]], dtype=torch.float64)
                      for k in ("deep", "early", "c3", "signed")]
        out = {}
        coding(decoder, pcpar, h, c, out)
        transport(field, reg, fmpar, a, h, out)
        compress(ae, aepar, h, out)
        top = (h @ fmpar["weight"].T + fmpar["bias"]).argmax(1)
        for key, x in [("deep", h), ("signed", s)]:
            d = (x - fmpar[key+"_mu"]) / fmpar[key+"_sd"] - fmpar[key+"_means"][top]
            out["md_"+key] = ((d @ fmpar[key+"_inv"]) * d).sum(1)
        tables.append(torch.stack(list(out.values()), dim=1))
    scores = torch.cat(tables).numpy()
    check(np.isfinite(scores).all(), "dynamic trajectory diverged")
    return list(out), scores


def setup():
    return [(net, {k: torch.as_tensor(v) for k, v in par.items() if np.asarray(v).dtype.kind in "fiu"})
            for net, par in weights()]


def calibrate_only():
    check(not (OUT / "lock.json").exists(), "existing lock")
    OUT.mkdir(parents=True, exist_ok=True)
    data, _, scenes = flow.normal_sets()
    networks = setup()
    store = {}
    for tag in ("dev", "cal17"):
        names, scores = score(networks, data[tag])
        store[tag] = scores
        print(tag, "n", len(scores), "medians")
        for key, first in (("pc", 0), ("flow", 1), ("ae", 1)):
            cols = [names.index(f"{key}_{j:02}") for j in (first, 4, 8, N)]
            print(key, np.median(scores[:, cols], axis=0))
    cuts = calibrate(store["cal17"])
    np.savez_compressed(OUT / "source.npz", **store)
    write(OUT / "lock.json", dict(code=signature(), methods=names, cuts=cuts.tolist(),
          source=digest(OUT / "source.npz"), source_scenes=scenes, sha=P["fit_hashes"],
          torch=str(torch.__version__), numpy=np.__version__))


def verify():
    lock = read(OUT / "lock.json")
    check(lock["code"] == signature() and lock["source"] == digest(OUT / "source.npz"), "calibration")
    with np.load(OUT / "source.npz", allow_pickle=False) as src:
        np.testing.assert_array_equal(calibrate(src["cal17"]), lock["cuts"])
    return lock


def evaluate():
    lock, nets = verify(), setup()
    check(not (OUT / "evaluation.json").exists(), "evaluation complete")
    folder = OUT / "scores"
    folder.mkdir(exist_ok=True)
    info = {}
    for tag, row in checked_groups(lock["source_scenes"]):
        start = time.perf_counter()
        names, scores = score(nets, row)
        check(names == lock["methods"], tag)
        elapsed = time.perf_counter() - start
        file = folder / (tag + ".npz")
        np.savez_compressed(file, values=scores, **{k: row[k] for k in FIELDS})
        info[tag] = dict(sha=digest(file), n=len(scores), seconds=elapsed)
        print(tag, len(scores), round(elapsed, 2))
    write(OUT / "evaluation.json", dict(lock=digest(OUT/"lock.json"), groups=info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("calibrate", "evaluate"))
    args = parser.parse_args()
    (calibrate_only if args.step == "calibrate" else evaluate)()
