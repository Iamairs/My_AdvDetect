"""对比式稳定干预，仅训练匹配本图的反射中心。负配对也只用原批正常图。"""

import time

import torch
import yaml
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from ops073 import HERE, OUT, T, C, base as b, models, reflected_position, trunk, tail
from fit073 import SEEDS, path, clean_fit, precompute, save_torch
from calibrate073 import frozen
from probes071 import mask_proj, polytope
from stages071 import stamp

Q = yaml.safe_load((HERE / "contrast.yaml").read_text(encoding="utf-8"))
H = Q["training"]
U = Q["probes"]
V = Q["readouts"]
DST = OUT / Q["folder"]


def signature():
    b.check(frozen() == Q["locked"], "parent changed")
    return {f: b.digest(HERE / f) for f in ("contrast073.py", "contrast.yaml")}


def dest(seed):
    b.check(seed in SEEDS, "seed")
    return DST / str(seed) / "paired.pt"


def ready(seed):
    file = dest(seed)
    meta = b.read(file.with_suffix(".json"))
    b.check(meta["code"] == signature() and meta["sha"] == b.digest(file), "contrast weights")
    b.check(meta["seed"] == seed and meta["step"] == T["steps"][H["inherit"]], "end of training")
    return meta


def model_for(seed, k):
    if k == "mirror_fixed":
        return None
    probe = models()["mirror"]
    p = dest(seed) if k == "paired" else path(seed, k)
    probe.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return probe.to(b.DEV).eval().requires_grad_(False)


def apply_bias(x, geometry, mask, bias):
    _, mid, width, t, sign = geometry
    active = mask & (width > C["mirror"]["width_floor"])
    value = reflected_position(t, bias)
    moved = torch.where(active, mid + (value - 0.5) * width * sign, F.pixel_unshuffle(x, 2))
    return F.pixel_shuffle(moved, 2).clamp(0, 1)


def mismatch(ids):
    # Most minibatches have no adjacent duplicates. Skip equal IDs if one occurs.
    which = torch.arange(len(ids), device=ids.device)
    all_next = (which[None, :] + which[:, None] + 1) % len(ids)
    unequal = ids[all_next] != ids[None, :]
    b.check(unequal.any(0).all().item(), "need at least two images")
    return all_next[unequal.long().argmax(0), which]


def pair_loss(net, x, original, probe, parity, j):
    mask = mask_proj(x.device, parity)
    geo = polytope(x, mask)
    bias = probe(geo[0])
    own = apply_bias(x, geo, mask, bias)
    other = apply_bias(x, geo, mask, bias[j])
    changed = tail(net, trunk(net, torch.cat((own, other))))[0]
    return (changed.view(2, len(x), -1) - original[None]).square().mean(2)


@torch.no_grad()
def development(net, data, probe, pace):
    values = []
    for x, z in zip(data[0].split(T["batch"]), data[2].split(T["batch"])):
        with b.paced(pace):
            idx = torch.arange(len(x), device=x.device).roll(-1)
            values.append(pair_loss(net, x, z, probe.eval(), H["parity"], idx).cpu())
    own, other = torch.cat(values, dim=1)
    return dict(
        own=own.mean().item(),
        other=other.mean().item(),
        ratio=(other.mean() / own.mean()).item(),
        win=(own < other).float().mean().item(),
    )


def fit(seed, net, train, dev, pace, code):
    file = dest(seed)
    if file.with_suffix(".json").exists():
        print("verified", seed, ready(seed)["dev"], flush=True)
        return
    b.setup(seed)
    key = H["inherit"]
    probe = models()[key].to(b.DEV)
    scale = development(net, train, probe, pace)["own"]
    probe.train()
    torch.manual_seed(seed + 100 * (list(T["steps"]).index(key) + 1))
    steps = T["steps"][key]
    opt = torch.optim.AdamW(probe.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, T["min_lr"])
    start = time.monotonic()
    window = []
    log = []
    for i in range(1, steps + 1):
        with b.paced(pace):
            ids = torch.randint(len(train[0]), (T["batch"],), device=b.DEV)
            parity = int(torch.randint(2, ()).item())
            a, c = pair_loss(net, train[0][ids], train[2][ids], probe, parity, mismatch(ids))
            loss = (torch.log1p(a / scale) + H["rank_weight"] * torch.log1p(a / (scale + c))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), T["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()
            window.append(loss.item())
        if i % T["log_interval"] == 0 or i == steps:
            row = dict(
                step=i,
                seconds=round(time.monotonic() - start, 1),
                loss=sum(window) / len(window),
                peak=pace.maximum,
            )
            print("paired", seed, row, flush=True)
            log.append(row)
            window.clear()
    b.check(not net.training and all(p.grad is None and not p.requires_grad for p in net.parameters()), "frozen")
    stats = {"paired": development(net, dev, probe, pace)}
    for k in ["mirror", "pixel"]:
        stats[k] = development(net, dev, model_for(seed, k), pace)
    m = stats["paired"]
    active = (
        m["win"] >= H["dev_min_correct"]
        and m["ratio"] >= H["dev_min_ratio"]
        and m["own"] <= H["dev_max_paired_response_scale"] * stats["mirror"]["own"]
    )
    print("dev", seed, stats, "pass", active, flush=True)
    file.parent.mkdir(exist_ok=True, parents=True)
    save_torch(file, probe.cpu().state_dict())
    b.write(
        file.with_suffix(".json"),
        dict(
            step=steps,
            scale=scale,
            dev=stats,
            active=active,
            seed=seed,
            code=code,
            sha=b.digest(file),
            at=stamp(),
            log=log,
        ),
    )
    ready(seed)


def main():
    code = signature()
    b.setup(SEEDS[0])
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    train, dev = (precompute(net, x, pace) for x in clean_fit(d))
    for seed in SEEDS:
        fit(seed, net, train, dev, pace, code)
    print("finished", stamp(), pace.maximum, pace.rest)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
