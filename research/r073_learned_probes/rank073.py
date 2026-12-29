"""K. 条件分布的分位反射及对照。网络间只共享输入格式和普通训练图。"""

import math

import torch
import yaml
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from ops073 import T, OUT, HERE, base as b, reflected_position
from fit073 import SEEDS, clean_fit, save_torch
import repeated073 as prev
import ordinary073 as ordinary
from fit071 import learned, proj_loss, saved
from probes071 import polytope, mask_proj, predictor
from stages071 import ensure_frozen, stamp

Q = yaml.safe_load((HERE / "rank.yaml").read_text(encoding="utf-8"))
U = Q["train"]
OP = Q["ops"]
DST = OUT / Q["folder"]
KEY = U["steps_key"]


def code():
    b.check(prev.fixed() == Q["parent"], "J freeze")
    for ref in U["reuse_seeds"]:
        ensure_frozen(ref, evaluation=True)
    return {k: b.digest(HERE / k) for k in ("rank.yaml", "rank073.py")}


def path(seed):
    return DST / str(seed) / "rank_noisy.pt"


def saved_original(seed):
    return U["reuse_seeds"][SEEDS.index(seed)]


def probabilities(logits):
    # Map the 33 grid masses to uniform density in their adjacent Voronoi cells.
    # Use a small uniform component to avoid zero-width intervals in CDF space.
    p = logits.double().softmax(1)
    n = p.shape[1]
    widths = torch.ones(1, n, 1, 1, dtype=p.dtype, device=p.device) / (n - 1)
    widths[:, 0] *= 0.5
    widths[:, -1] *= 0.5
    prob = (1 - U["uniform_prior"]) * p + U["uniform_prior"] * widths
    cdf = prob.cumsum(1)
    return prob, cdf


def quantile(t, prob, cdf):
    n = prob.shape[1]
    # Location of a value in its nearest grid cell, accounting for endpoint half cells.
    index = (t * (n - 1) + 0.5).floor().long().clamp(0, n - 1)
    width = torch.where((index == 0) | (index == n - 1), 0.5, 1.0)
    pos = (t * (n - 1) - (index.double() - 0.5).clamp_min(0)) / width
    return (cdf.gather(1, index) - (1 - pos) * prob.gather(1, index)).clamp(0, 1)


def inverse(u, prob, cdf):
    n = prob.shape[1]
    table = cdf.movedim(1, -1).contiguous()
    index = torch.searchsorted(table, u.movedim(1, -1).contiguous()).movedim(-1, 1).clamp_max(n - 1)
    width = torch.where((index == 0) | (index == n - 1), 0.5, 1.0)
    frac = 1 - (cdf.gather(1, index) - u) / prob.gather(1, index)
    return (((index.double() - 0.5).clamp_min(0) + frac * width) / (n - 1)).clamp(0, 1)


def make(x, geo, mask, where):
    _, mid, width, _, sign = geo
    active = mask & (width > U["width_eps"])
    p = F.pixel_unshuffle(x, 2)
    q = mid.double() + (where - 0.5) * width.double() * sign
    return F.pixel_shuffle(torch.where(active, q.to(p), p), 2).clamp(0, 1)


def variants(x, probes, primary_only=False):
    mask = mask_proj(x.device, U["parity"])
    geo = polytope(x, mask)
    t = geo[3].double()
    for k, model in probes.items():
        prob, cdf = probabilities(model(geo[0]))
        a = quantile(t, prob, cdf)
        yield k, make(x, geo, mask, inverse(1 - a, prob, cdf))
        if k == "rank" and not primary_only:
            # Compare a reflection about the same median, and another measure-preserving pairing.
            median = inverse(torch.full_like(t, 0.5), prob, cdf)
            bias = 2 * torch.logit(median, eps=U["median_clip"])
            yield "rank_median", make(x, geo, mask, reflected_position(t, bias))
            yield "rank_half", make(x, geo, mask, inverse((a + 0.5) % 1, prob, cdf))


def identity(seed):
    p = path(seed)
    meta = b.read(p.with_suffix(".json"))
    b.check(meta["code"] == code() and meta["seed"] == seed, "K training signature")
    b.check(
        meta["original"] == b.digest(saved(saved_original(seed), KEY)) and meta["sha"] == b.digest(p),
        "K weights",
    )
    b.check(meta["active"], "K failed normal pre-check")
    return b.digest(p.with_suffix(".json"))


def get_modules(seed):
    m = predictor(KEY)
    m.load_state_dict(torch.load(path(seed), map_location="cpu", weights_only=True))
    return dict(rank=learned(saved_original(seed), KEY), rank_noisy=m.eval().to(b.DEV).requires_grad_(False))


@torch.no_grad()
def dev_check(probes, x, pace):
    rows = []
    for a in x.split(T["batch"]):
        with b.paced(pace):
            v = dict(variants(a, probes))
            c = {k + "_loss": proj_loss(m, a, U["parity"]).item() for k, m in probes.items()}
            for k, y in v.items():
                b.check(y.min() >= 0 and y.max() <= 1, "K bounds")
                c[k + "_mse"] = (y - a).square().mean().item()
            for k, y in probes.items():
                recovered = next(variants(v[k], {k: y}, True))[1]
                e = (recovered - a).abs()
                c[k + "_max_roundtrip"] = e.max().item()
                c[k + "_mae_roundtrip"] = e.mean().item()
            rows.append(c)
    return {
        k: (max(row[k] for row in rows) if "max" in k else sum(row[k] for row in rows) / len(rows))
        for k in rows[0]
    }


def fit(seed, x, dev, pace, sigma, sign):
    p = path(seed)
    if p.with_suffix(".json").exists():
        print("verified", seed, identity(seed), flush=True)
        return
    b.setup(seed)
    model = predictor(KEY).to(b.DEV).train()
    gen = torch.Generator(device=b.DEV).manual_seed(seed + U["noise_seed"])
    steps = b.T["steps"][KEY]
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, T["min_lr"])
    losses = []
    logs = []
    for i in range(1, steps + 1):
        with b.paced(pace):
            ids = torch.randint(len(x), (T["batch"],), device=x.device)
            a = x[ids]
            a[1::2] = ordinary.noisy(a[1::2], sigma, gen)
            loss = proj_loss(model, a, int(torch.randint(2, ()).item()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()
            losses.append(loss.item())
        if i % T["log_interval"] == 0 or i == steps:
            row = dict(step=i, loss=sum(losses) / len(losses), peak=pace.maximum, at=stamp())
            print("K", seed, row, flush=True)
            logs.append(row)
            losses.clear()
    p.parent.mkdir(parents=True, exist_ok=True)
    save_torch(p, model.cpu().state_dict())
    probes = get_modules(seed)
    metrics = dev_check(probes, dev, pace)
    uniform = math.log(b.OP[KEY]["levels"])
    active = all(
        metrics[k + "_loss"] < uniform and math.sqrt(metrics[k + "_mse"]) > U["dev_min_move"] for k in probes
    )
    b.check(code() == sign, "K code")
    b.write(
        p.with_suffix(".json"),
        dict(
            code=sign,
            seed=seed,
            sha=b.digest(p),
            dev=metrics,
            active=active,
            original=b.digest(saved(saved_original(seed), KEY)),
            sigma=sigma,
            log=logs,
        ),
    )
    print("dev K", seed, metrics, active, flush=True)


def main():
    sign = code()
    b.setup(SEEDS[0])
    d = b.source_data()
    x, dev = clean_fit(d)
    pace = d.Pace()
    sigma = ordinary.noise_scale(x)
    for seed in SEEDS:
        fit(seed, x, dev, pace, sigma, sign)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
