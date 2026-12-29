"""保持一对小块的总能量。网络无法看见被反射的两个细节值。"""

import math

import torch
import yaml
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from ops073 import HERE, OUT, T, base as b, trunk, tail
from fit073 import SEEDS, clean_fit, precompute, save_torch
from calibrate073 import frozen
from probes071 import Local, local_stats, mask_proj
from stages071 import stamp

G = yaml.safe_load((HERE / "orthogonal.yaml").read_text(encoding="utf-8"))
PAIR = G["pair"]
TR = G["train"]
DST = OUT / G["folder"]
assert (PAIR["cell_width"], PAIR["side"]) == (2, 2)


def choose(v, parity):
    return v[:, :, ::2, parity::2], v[:, :, 1::2, 1 - parity :: 2]


def unpack_cells(a, c, parity):
    zeros = torch.zeros_like(a)
    items = [zeros, zeros, zeros, zeros]
    items[parity] = a
    items[3 - parity] = c
    return F.pixel_shuffle(torch.cat(items, 1), 2)


def prepare(x, parity):
    mask = mask_proj(x.device, parity)
    p = F.pixel_unshuffle(x, 2)
    s = p.new_tensor([1.0, -1.0, -1.0, 1.0])[None, :, None, None] * 0.5
    u = (p * s).sum(1, keepdim=True)
    q = torch.where(mask, p - s * u, p)
    # The bound and the network input depend only on the orthogonal complement.
    room = 2 * torch.minimum(q, 1 - q).amin(1, True)
    a, c = choose(u, parity)
    ra, rc = choose(room, parity)
    radius = torch.sqrt(a.square() + c.square())
    eligible = radius + PAIR["floor"] < torch.minimum(ra, rc)
    context = torch.cat([local_stats(q), room * mask, mask.expand_as(room).to(q)], 1)
    return dict(p=p, s=s, a=a, c=c, eligible=eligible, context=context, parity=parity)


def reflect(g, theta):
    a, c = g["a"], g["c"]
    cos, sin = (2 * theta).cos(), (2 * theta).sin()
    da = torch.where(g["eligible"], cos * a + sin * c - a, 0.0)
    dc = torch.where(g["eligible"], sin * a - cos * c - c, 0.0)
    return F.pixel_shuffle(g["p"] + g["s"] * unpack_cells(da, dc, g["parity"]), 2)


class Axis(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Local(PAIR["blind_channels"], 1)
        nn.init.zeros_(self.net.end[-1].weight)
        nn.init.zeros_(self.net.end[-1].bias)

    def forward(self, g):
        a, c = choose(self.net(g["context"]), g["parity"])
        return PAIR["angle"] + 0.5 * (a + c)


def random_axis(device):
    gen = torch.Generator(device=device).manual_seed(PAIR["random_seed"])
    return torch.rand((1, 1, 32, 32), generator=gen, device=device) * math.pi


def variants(g, modules, r):
    theta = modules["ortho"](g)
    return dict(
        ortho=reflect(g, theta),
        ortho_pixel=reflect(g, modules["ortho_pixel"](g)),
        ortho_swap=reflect(g, torch.full_like(theta, PAIR["angle"])),
        ortho_random=reflect(g, r),
        ortho_roll=reflect(g, theta.roll(tuple(PAIR["roll"]), (-2, -1))),
    )


def loc(seed, name):
    b.check(seed in SEEDS and name in TR["names"], "G training")
    return DST / str(seed) / (name + ".pt")


def signature():
    b.check(frozen() == G["parent"], "base freeze")
    return {k: b.digest(HERE / k) for k in ("orthogonal073.py", "orthogonal.yaml")}


def read_weights(seed, key, code):
    pt = loc(seed, key)
    meta = b.read(pt.with_suffix(".json"))
    b.check(
        meta["sha"] == b.digest(pt) and meta["code"] == code and meta["name"] == key and meta["seed"] == seed,
        "G weight",
    )
    model = Axis()
    model.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
    return model.to(b.DEV).eval().requires_grad_(False)


def fit(seed, key, train, net, pace, code):
    dest = loc(seed, key)
    if dest.with_suffix(".json").exists():
        return read_weights(seed, key, code)
    b.setup(seed + TR["offset"])
    model = Axis().to(b.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    steps = T["steps"][TR["steps_key"]]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, T["min_lr"])
    window = []
    log = []
    for i in range(1, steps + 1):
        with b.paced(pace):
            ids = torch.randint(len(train[0]), (T["batch"],), device=b.DEV)
            parity = int(torch.randint(2, ()).item())
            x = train[0][ids]
            cells = prepare(x, parity)
            y = reflect(cells, model(cells))
            if key == "ortho":
                value = (tail(net, trunk(net, y))[0] - train[2][ids]).square().mean()
            else:
                value = (x - y).square().mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()
            window.append(value.item())
        if i % T["log_interval"] == 0 or i == steps:
            row = dict(step=i, loss=sum(window) / len(window), peak=pace.maximum, at=stamp())
            print("G", seed, key, row, flush=True)
            log.append(row)
            window.clear()
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_torch(dest, model.cpu().state_dict())
    b.write(dest.with_suffix(".json"), dict(seed=seed, name=key, log=log, code=code, sha=b.digest(dest)))
    return read_weights(seed, key, code)


@torch.no_grad()
def batch(x, net, modules, r, original=None):
    cells = prepare(x, PAIR["parity"])
    if original is None:
        original, _, z = tail(net, trunk(net, x))
        data = {"z": z}
    else:
        data = {}
    data["covered"] = cells["eligible"].float().mean((1, 2, 3))
    for key, y in variants(cells, modules, r).items():
        b.check(y.min() >= 0 and y.max() <= 1, "bounds")
        torch.testing.assert_close(y.square().sum((1, 2, 3)), x.square().sum((1, 2, 3)), rtol=1e-6, atol=1e-7)
        u, _, z = tail(net, trunk(net, y))
        data[key] = (u - original).square().mean(1)
        data[key + "_move"] = (y - x).square().mean((1, 2, 3))
        data[key + "_after"] = z.argmax(1)
    return data


def dev_path(seed):
    return DST / str(seed) / "dev.json"


def main():
    b.setup(SEEDS[0])
    code = signature()
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    train, dev = (precompute(net, x, pace) for x in clean_fit(d))
    r = random_axis(b.DEV)
    active = True
    for seed in SEEDS:
        modules = {k: fit(seed, k, train, net, pace, code) for k in TR["names"]}
        rows = []
        for x, original in zip(dev[0].split(T["batch"]), dev[2].split(T["batch"])):
            with b.paced(pace):
                rows.append(batch(x, net, modules, r, original))
        data = {k: float(torch.cat([q[k] for q in rows]).mean()) for k in rows[0] if not k.endswith("_after")}
        ratio = data["ortho"] / min(data["ortho_swap"], data["ortho_random"])
        active = (
            active
            and data["covered"] >= TR["dev_active_min"]
            and math.sqrt(data["ortho_move"]) >= TR["dev_motion_min"]
            and ratio <= TR["dev_max_ratio_to_best_fixed"]
        )
        record = dict(
            code=code,
            seed=seed,
            weights={k: b.digest(loc(seed, k)) for k in modules},
            dev=data,
            ratio=ratio,
            active=active,
        )
        if dev_path(seed).exists():
            b.check(record == b.read(dev_path(seed)), "G development")
        else:
            b.write(dev_path(seed), record)
        print("dev", seed, data, "ratio", ratio, "active", active, pace.maximum, pace.rest, flush=True)
        if not active:
            break


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
