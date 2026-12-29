"""H. 使用正常拟合图估计普通测量起伏对反射响应的影响。"""

import torch
import yaml
from threadpoolctl import threadpool_limits

from ops073 import HERE, OUT, T, C, base as b, models, mirror, trunk, tail
from fit073 import SEEDS, clean_fit, save_torch
from calibrate073 import frozen
from score073 import fit_moments, to_device, calibrated
from contrast073 import model_for
from stages071 import stamp

CFG = yaml.safe_load((HERE / "ordinary.yaml").read_text(encoding="utf-8"))
DST = OUT / CFG["folder"]
MS = CFG["normal"]
READ = CFG["readout"]
NAMES = CFG["operations"]
PARENT = CFG["train"]["same_as"]
b.check(C["ridge"] == READ["shrinkage"] and MS["fit_draws"] == 1, "normal moments")


def files(seed):
    d = DST / str(seed)
    return d / "sensor.pt", d / "statistics.pt", d / "fit.json"


def signature():
    b.check(frozen() == CFG["parent"], "frozen parent")
    return {k: b.digest(HERE / k) for k in ("ordinary.yaml", "ordinary073.py", "contrast073.py")}


def fitted(seed):
    weight, stats, path = files(seed)
    meta = b.read(path)
    b.check(meta["seed"] == seed and meta["code"] == signature(), "H settings")
    b.check(meta["weight"] == b.digest(weight) and meta["stats"] == b.digest(stats), "H weights or statistics")
    b.check(meta["log"][-1]["step"] == T["steps"][PARENT], "H step")
    return b.digest(path)


def noise_scale(x):
    v = x.double().cpu()[:, 0]
    hh = (v[:, ::2, ::2] - v[:, ::2, 1::2] - v[:, 1::2, ::2] + v[:, 1::2, 1::2]).flatten(1) / 2
    dev = (hh - hh.quantile(0.5, dim=1, keepdim=True)).abs()
    vals = dev.quantile(0.5, dim=1) / MS["gaussian_quantile"]
    sigma = vals.quantile(0.5).item()
    b.check(0 < sigma < 1, "MAD scale")
    return sigma


def noisy(x, sigma, g):
    return (x + sigma * torch.randn(x.shape, device=x.device, generator=g)).clamp(0, 1)


def signed(net, x):
    return tail(net, trunk(net, x))[0]


def fit_network(seed, net, x, sigma, pace):
    b.setup(seed)
    m = models()[PARENT].to(b.DEV).train()
    torch.manual_seed(seed + 100 * (list(T["steps"]).index(PARENT) + 1))
    noise = torch.Generator(device=b.DEV).manual_seed(seed + MS["train_offset"])
    changes = torch.arange(T["batch"], device=b.DEV) % CFG["train"]["unchanged_every"] != 0
    opt = torch.optim.AdamW(m.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    steps = T["steps"][PARENT]
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, T["min_lr"])
    log = []
    pairs = []
    for i in range(1, steps + 1):
        with b.paced(pace):
            ids = torch.randint(len(x), (T["batch"],), device=b.DEV)
            parity = int(torch.randint(2, ()).item())
            a = x[ids].clone()
            a[changes] = noisy(a[changes], sigma, noise)
            # No restoration target. The classifier sees this exact noisy input on both sides.
            with torch.no_grad():
                reference = signed(net, a)
            z = signed(net, mirror(a, m, parity))
            loss = (z - reference).square().mean(1)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), T["clip"], error_if_nonfinite=True)
            opt.step()
            sch.step()
            pairs.append(torch.stack([loss[~changes].detach().mean(), loss[changes].detach().mean()]))
        if i % T["log_interval"] == 0 or i == steps:
            clean, ordinary = torch.stack(pairs).mean(0).cpu().tolist()
            log.append(dict(step=i, clean=clean, ordinary=ordinary, at=stamp(), peak=pace.maximum))
            print("H", seed, log[-1], flush=True)
            pairs.clear()
    b.check(not net.training and all(p.grad is None and not p.requires_grad for p in net.parameters()), "frozen")
    return m.eval().requires_grad_(False), log


def get_modules(seed, m=None):
    if m is None:
        m = models()[PARENT]
        m.load_state_dict(torch.load(files(seed)[0], map_location="cpu", weights_only=True))
        m = m.to(b.DEV).eval().requires_grad_(False)
    return {k: m if k == "sensor" else model_for(seed, k) for k in NAMES}


def responses(x, net, probes):
    base, _, z = tail(net, trunk(net, x))
    ans = dict(z=z)
    delta = {}
    for key, model in probes.items():
        y = mirror(x, model, parity=0)
        v, _, q = tail(net, trunk(net, y))
        u = v - base
        delta[key] = u
        ans[key] = u.square().mean(1)
        if key == "sensor":
            ans["sensor_move"] = (y - x).square().flatten(1).mean(1)
            ans["sensor_after"] = q.argmax(1)
            ans["sensor_delta"] = u
    return ans, delta


def moments(d0, d1):
    """Fit a line in signed-response space, with one common within-condition covariance."""
    clean = fit_moments(d0[:, None])
    first = d0.double() - clean["mu"]
    direction = (d1.double() - d0.double()).mean(0)
    last = d1.double() - clean["mu"] - direction
    z = torch.cat([first, last])
    cov = z.T @ z / (len(z) - 2)
    cov.diagonal().add_(cov.diagonal().mean() * READ["shrinkage"])
    L = torch.linalg.cholesky(cov)
    W = torch.linalg.solve_triangular(L, torch.eye(len(L), dtype=L.dtype), upper=False).T.contiguous()
    return dict(mu=clean["mu"], whitening=clean["whitening"], pooled=W, direction=direction)


def project(d, stat):
    v = (d.double() - stat["mu"]) @ stat["pooled"]
    w = stat["direction"] @ stat["pooled"]
    a = ((v @ w) / w.square().sum().clamp_min(READ["floor"])).clamp_min(0)
    return dict(pooled=v.square().sum(1), coefficient=a, profile=(v - a[:, None] * w).square().sum(1))


def all_scores(x, net, probes, stats):
    ans, delta = responses(x, net, probes)
    for key, u in delta.items():
        ans.update({key + "_" + k: v for k, v in project(u, stats[key]).items()})
        ans[key + "_cov"] = calibrated(u[:, None], stats[key])
    return ans


@torch.no_grad()
def observed(x, net, probes, pace):
    rows = []
    for v in x.split(T["batch"]):
        with b.paced(pace):
            rows.append({k: h.cpu() for k, h in responses(v, net, probes)[1].items()})
    return {k: torch.cat([row[k] for row in rows]) for k in probes}


def train(seed, net, pace, x, dev, sigma):
    weight, stats, path = files(seed)
    if path.exists():
        print("H verified", seed, fitted(seed), flush=True)
        return
    code = signature()
    m, log = fit_network(seed, net, x, sigma, pace)
    probes = get_modules(seed, m)
    generator = torch.Generator(device=b.DEV).manual_seed(MS["fit_seed"])
    noisy_fit = noisy(x, sigma, generator)
    noisy_dev = noisy(dev, sigma, generator)
    d0 = observed(x, net, probes, pace)
    d1 = observed(noisy_fit, net, probes, pace)
    models_fit = {k: moments(d0[k], d1[k]) for k in NAMES}
    diagnostics = {}
    for tag, images in (("dev", dev), ("dev_with_noise", noisy_dev)):
        obs = observed(images, net, probes, pace)
        diagnostics[tag] = {}
        for name, v in obs.items():
            q = project(v, models_fit[name])
            diagnostics[tag][name] = dict(
                raw=v.square().mean().item(), **{k: t.median().item() for k, t in q.items()}
            )
    weight.parent.mkdir(exist_ok=True, parents=True)
    save_torch(weight, m.cpu().state_dict())
    save_torch(stats, models_fit)
    b.check(code == signature(), "changed while fitting")
    b.write(
        path,
        dict(
            at=stamp(),
            seed=seed,
            code=code,
            weight=b.digest(weight),
            stats=b.digest(stats),
            sigma=sigma,
            normal_hash=b.hash_array(noisy_fit.cpu().numpy()),
            log=log,
            dev=diagnostics,
            peak=pace.maximum,
        ),
    )
    print(
        "fitted H",
        seed,
        fitted(seed),
        diagnostics["dev"]["sensor"],
        diagnostics["dev_with_noise"]["sensor"],
        flush=True,
    )


def load_stats(seed):
    return to_device(torch.load(files(seed)[1], map_location="cpu", weights_only=True))


def main():
    b.setup(SEEDS[0])
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    x, dev = clean_fit(d)
    sigma = noise_scale(x)
    print("H normal scale", sigma, flush=True)
    for seed in SEEDS:
        train(seed, net, pace, x, dev, sigma)
    print("finished", stamp(), pace.maximum, pace.rest)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
