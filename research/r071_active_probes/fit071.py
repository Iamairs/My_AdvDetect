"""Train five separate networks from ordinary 17-degree images. Swaps need no fit."""
import argparse
import platform
import time

import numpy as np
import torch

from base071 import (P, R, T, OP, EPS, DEV, INFO, setup, check, digest, read, write, train_sign, seed_dir,
                     manifest, source_data, checked_model, load_clean, paced, hash_array, energy, net_features)
from probes071 import (predictor, plans, polytope, mask_proj, conditional_loss, reduce_a, split_bands,
                       interaction_data, rotated)


def saved(seed, name):
    return seed_dir(seed) / f"{name}.pt"


def learned(seed, name):
    path = saved(seed, name)
    meta = read(path.with_suffix(".json"))
    check(meta["code"] == train_sign() and meta["sha"] == digest(path), "network identity")
    m = predictor(name)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.to(DEV).eval().requires_grad_(False)


def full(net, x):
    return net_features(net, x, True)


def proj_loss(model, x, parity):
    mask = mask_proj(x.device, parity)
    v, _, width, t, _ = polytope(x, mask)
    act = mask & (width > EPS)
    pred = model(v)
    return conditional_loss(pred, t, act).mean()


def cancellation(net, comp, x, z, mask):
    a = reduce_a(x, mask)
    with torch.no_grad():
        initial = net_features(net, a)[0] - z
    ab, shift = comp(a, mask, initial)
    final = net_features(net, ab)[0] - z
    effort = shift.square().mean((1, 2, 3)) / ((a-x).square().mean((1, 2, 3)) + EPS)
    return energy(final), energy(initial), effort


def training_loss(name, p, net, x, z, maps, g, data=None):
    if name == "proj":
        return proj_loss(p, x, int(torch.randint(2, ()).item()))
    if name == "interact":
        u, t = data
        j = torch.randint(len(u), (T["interaction_batch"],), device=DEV)
        return p.loss(u[j], t[j]).mean()
    if name == "cancel":
        a = torch.randint(len(g["cancel"]), (len(x),), device=DEV)
        after, prior, effort = cancellation(net, p, x, z, g["cancel"][a])
        return (after / (prior.detach() + OP["cancel"]["floor"]) + OP["cancel"]["effort"] * effort).mean()
    if name == "conflict":
        coarse, _ = split_bands(x, p(x))
        return energy(full(net, coarse)[1] - maps).mean()
    if name == "invariant":
        candidates = p(x)
        # One column per image, uniform on the three probes, no classifier updates.
        j = torch.randint(3, (len(x),), device=DEV)
        y = candidates[torch.arange(len(x), device=DEV), j]
        return energy(full(net, y)[1] - maps).mean()
    raise ValueError(name)


@torch.no_grad()
def precompute(net, x, g, pace):
    rows = []
    for a in x.split(R["chunk"]):
        with paced(pace):
            z, h = full(net, a)
            u, y, _, _ = interaction_data(net, a, z, g["interact"])
            rows.append((z, h, u.flatten(0, 1), y.flatten(0, 1)))
    return tuple(map(torch.cat, zip(*rows)))


@torch.no_grad()
def validate_model(name, model, net, x, data, g, pace):
    z, h, u, y = data
    if name == "interact":
        pred, _ = model(u)
        return dict(pred_mse=energy(pred-y).mean().item(), zero_mse=energy(y).mean().item(),
                    normalized_loss=model.loss(u, y).mean().item())
    rows = []
    for ii in torch.arange(len(x), device=DEV).split(R["chunk"]):
        with paced(pace):
            v = x[ii]
            if name == "proj":
                mask = mask_proj(DEV)
                ctx, _, width, t, _ = polytope(v, mask)
                logits = model(ctx)
                active = mask & (width > EPS)
                nll = conditional_loss(logits, t, active)
                baseline = conditional_loss(torch.zeros_like(logits), t, active)
                vals = dict(interpolated_ce=nll, uniform_ce=baseline)
            elif name == "cancel":
                group = []
                for mask in g["cancel"]:
                    expanded = mask[None].expand(len(v), -1, -1, -1)
                    group.append(cancellation(net, model, v, z[ii], expanded))
                final, initial, effort = [torch.stack(a).mean(0) for a in zip(*group)]
                vals = dict(residual=final, original=initial, energy_ratio=effort,
                            improved=(final < initial).float())
            elif name == "conflict":
                w = model(v)
                c, _ = split_bands(v, w)
                simple, _ = split_bands(v, torch.full_like(w, 0.5))
                vals = dict(mse=energy(full(net, c)[1]-h[ii]), fixed_mse=energy(full(net, simple)[1]-h[ii]),
                            mixing_sd=w.flatten(1).std(1))
            elif name == "invariant":
                def measure(t):
                    _, stages = net.forward_with_stages(t.flatten(0, 1))
                    dl = stages[-1].reshape(len(v), 3, -1) - h[ii, None]
                    da = stages[0].reshape(len(v), 3, -1) - shallow[:, None]
                    return energy(dl).mean(1), energy(da).mean(1)
                shallow = net.forward_with_stages(v)[1][0].flatten(1)
                views, control = model(v), rotated(v, g["invariant"])
                trained, a = measure(views)
                random, b = measure(control)
                vals = dict(mse=trained, random_mse=random, early_mse=a, early_random=b,
                            improved=(trained < random).float(),
                            rms=(views-v[:, None]).square().flatten(1).mean(1).sqrt())
            else:
                raise ValueError(name)
            rows.append(vals)
    return {k: float(torch.cat([v[k] for v in rows]).mean()) for k in rows[0]}


def train(seed, name, d, frozen, g, x, dev, fit_data, dev_data, pace):
    path = saved(seed, name)
    if path.with_suffix(".json").exists():
        learned(seed, name)
        print("verified existing", seed, name, flush=True)
        return
    local_seed = seed + 100 * list(T["steps"]).index(name)
    setup(local_seed)
    print("begin", name, "seed", local_seed, flush=True)
    start = time.perf_counter()
    model = predictor(name).to(DEV).train()
    z, h, u, y = fit_data
    steps = T["steps"][name]
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, T["min_lr"])
    trace = []
    window = []
    for j in range(1, steps + 1):
        with paced(pace):
            idx = torch.randint(len(x), (T["batch"],), device=DEV)
            val = training_loss(name, model, frozen, x[idx], z[idx], h[idx], g, (u, y))
            opt.zero_grad(set_to_none=True)
            val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_limit"], error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            window.append(val.detach().item())
        if j % T["log_every"] == 0 or j == steps:
            record = dict(step=j, loss=float(np.mean(window)), elapsed=round(time.perf_counter()-start, 2),
                          peak=pace.maximum)
            trace.append(record)
            window.clear()
            print(name, record, flush=True)
    check(all(p.grad is None and not p.requires_grad for p in frozen.parameters()), "classifier gradient")
    dev_stats = validate_model(name, model.eval(), frozen, dev, dev_data, g, pace)
    print("development", name, dev_stats, flush=True)
    torch.save(model.cpu().state_dict(), path)
    write(path.with_suffix(".json"), dict(seed=seed, local_seed=local_seed, name=name,
          n_parameters=sum(p.numel() for p in model.parameters()), classifier=INFO["weight"],
          code=train_sign(), sha=digest(path), split=digest(path.parent / "fit.json"),
          log=trace, dev_stats=dev_stats, seconds=time.perf_counter()-start, peak=pace.maximum))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, nargs="+", default=T["seeds"])
    args = parser.parse_args()
    setup()
    d, net = source_data(), checked_model()
    g, pace = plans(DEV), d.Pace()
    x = load_clean(d, "fit")[0]
    dev = load_clean(d, "dev")[0]
    base = dict(split=manifest(d), code=train_sign(), dataset=INFO["digest"], weight=INFO["weight"],
                fit_pixels=hash_array(x.cpu().numpy()), dev_pixels=hash_array(dev.cpu().numpy()),
                torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                device=torch.cuda.get_device_name())
    print("17-degree clean training only", len(x), len(dev), base["device"], flush=True)
    fit_data, dev_data = [precompute(net, a, g, pace) for a in (x, dev)]
    for seed in args.seed:
        folder = seed_dir(seed)
        lock = folder / "fit.json"
        if lock.exists():
            check(read(lock) == base, "training lock differs")
        else:
            write(lock, base)
        for name in T["steps"]:
            train(seed, name, d, net, g, x, dev, fit_data, dev_data, pace)
    print("all scheduled fits complete", pace.maximum, pace.rest, flush=True)


if __name__ == "__main__":
    main()
