"""只读正常拟合图和开发图。所有权重固定后才允许在另一入口做评价。"""

import argparse
import platform
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ops073 import (
    base as b,
    HERE,
    P,
    OUT,
    T,
    C,
    fit_basis,
    models,
    weight_names,
    trunk,
    tail,
    loss_on_batch,
    transform,
    mean_square,
)
from stages071 import ensure_frozen, read_fit, stamp
from base071 import check, read, write, digest, hash_array, paced

SEEDS = (T["seed"], T["repeat_seed"])
DEVICE = b.DEV
ORIG = P["previous_seed"]


def link():
    check(digest(b.OUT / "frozen.json") == P["previous_lock"], "original freeze")
    ensure_frozen(ORIG, evaluation=True)
    check(b.T["seeds"][0] == ORIG and T["batch"] == b.R["chunk"], "reference")
    check(set(weight_names()) == set(T["steps"]), "training lengths")
    return {k: digest(HERE / k) for k in ("ops073.py", "fit073.py", "protocol.yaml")}


def clean_fit(d):
    old = read_fit(ORIG, d)
    fit = b.load_clean(d, "fit")[0]
    dev = b.load_clean(d, "dev")[0]
    check(hash_array(fit.cpu().numpy()) == old["fit_pixels"], "training input")
    check((len(fit), len(dev)) == (512, 128), "split")
    return fit, dev


@torch.no_grad()
def precompute(net, x, pace):
    features = []
    for a in x.split(T["batch"]):
        with paced(pace):
            h = trunk(net, a)
            signed, maps, logits = tail(net, h)
            q, v = net.forward_with_stages(a)
            torch.testing.assert_close(q, logits, rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(v[-1], maps, rtol=1e-4, atol=2e-5)
            features.append((a, h, signed))
    return tuple(torch.cat(k) for k in zip(*features))


def save_torch(path, d):
    tmp = path.with_suffix(".pt.part")
    torch.save(d, tmp)
    tmp.replace(path)


@torch.no_grad()
def dev_read(name, probe, net, data, basis, pace):
    rows = []
    for x, h, z in zip(*(v.split(T["batch"]) for v in data)):
        with paced(pace):
            y = transform(name, probe, x, h, basis, parity=0)
            internal = name in ("hidden", "local")
            v = y.flatten(0, 1)
            w = tail(net, v if internal else trunk(net, v))[0]
            err = mean_square(w.unflatten(0, (len(x), -1)) - z[:, None])
            work = mean_square(y - (h if internal else x)[:, None])
            rows.append(torch.stack((err, work), 1).cpu())
    v = torch.cat(rows)
    return {"dev_response": float(v[:, 0].mean()), "dev_movement": float(v[:, 1].mean())}


def path(seed, name):
    return OUT / str(seed) / (name + ".pt")


def fit_one(seed, name, probe, net, data, dev, basis, pace, lock):
    dest = path(seed, name)
    meta = dest.with_suffix(".json")
    if meta.exists():
        v = read(meta)
        check(v["sha"] == digest(dest) and v["fit"] == lock and v["seed"] == seed, "resume")
        print("verified", seed, name, v["dev_response"], flush=True)
        return
    torch.manual_seed(seed + 100 * (weight_names().index(name) + 1))
    probe = probe.to(DEVICE).train()
    steps = T["steps"][name]
    opt = torch.optim.AdamW(probe.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, T["min_lr"])
    log = []
    window = []
    start = time.monotonic()
    print("begin", stamp(), seed, name, flush=True)
    for i in range(1, steps + 1):
        with paced(pace):
            ids = torch.randint(len(data[0]), (T["batch"],), device=DEVICE)
            parity = int(torch.randint(2, ()).item())
            x, h, z = (v[ids] for v in data)
            loss = loss_on_batch(name, probe, net, x, h, z, basis, parity).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), T["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()
            window.append(loss.detach().item())
        if i % T["log_interval"] == 0 or i == steps:
            row = dict(
                step=i,
                loss=float(np.mean(window)),
                seconds=round(time.monotonic() - start, 2),
                peak=pace.maximum,
            )
            log.append(row)
            print(seed, name, row, "rest", round(pace.rest, 1), flush=True)
            window.clear()
    check(not net.training and all(p.grad is None and not p.requires_grad for p in net.parameters()), "frozen")
    scores = dev_read(name, probe.eval(), net, dev, basis, pace)
    check(all(v > 0 and np.isfinite(v) for v in scores.values()), "finite nontrivial development")
    dest.parent.mkdir(exist_ok=True, parents=True)
    save_torch(dest, probe.cpu().state_dict())
    write(
        meta,
        dict(
            name=name,
            seed=seed,
            fit=lock,
            sha=digest(dest),
            log=log,
            parameters=sum(p.numel() for p in probe.parameters()),
            **scores,
            at=stamp(),
        ),
    )
    print("done", seed, name, scores, flush=True)


def fitted(seed):
    check(seed in SEEDS, seed)
    state = read(OUT / "fit.json")
    check(state["signature"] == link() and state["basis"] == digest(OUT / "basis.pt"), "base state")
    sha = digest(OUT / "fit.json")
    weights = {}
    for name in weight_names():
        pt = path(seed, name)
        record = read(pt.with_suffix(".json"))
        check(record["name"] == name and record["seed"] == seed and record["fit"] == sha, name)
        check(record["sha"] == digest(pt) and record["log"][-1]["step"] == T["steps"][name], name)
        weights[name] = record["sha"]
    return dict(fit=sha, seed=seed, weights=weights)


def run(selected):
    b.setup(SEEDS[0])
    signature = link()
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    x, dev = clean_fit(d)
    print("clean training", stamp(), torch.cuda.get_device_name(), torch.__version__, flush=True)
    data = precompute(net, x, pace)
    dev_data = precompute(net, dev, pace)
    OUT.mkdir(exist_ok=True, parents=True)
    state = OUT / "fit.json"
    file = OUT / "basis.pt"
    if not state.exists():
        basis = fit_basis(data[1])
        save_torch(file, basis)
        write(
            state,
            dict(
                signature=signature,
                weight=b.INFO["weight"],
                manifest=b.INFO["digest"],
                split=b.manifest(d),
                basis=digest(file),
                dev_pixels=hash_array(dev.cpu().numpy()),
                torch=str(torch.__version__),
                numpy=np.__version__,
                python=platform.python_version(),
                gpu=torch.cuda.get_device_name(),
                at=stamp(),
            ),
        )
    start = read(state)
    check(start["signature"] == signature and start["basis"] == digest(file), "resume fit")
    check(
        start["split"] == b.manifest(d) and start["dev_pixels"] == hash_array(dev.cpu().numpy()), "resume data"
    )
    basis = torch.load(file, weights_only=True, map_location=DEVICE)
    print(
        "fitted basis",
        stamp(),
        [float(x) for x in basis["scale"].flatten()[[0, C["hidden"]["keep"] - 1, -1]]],
        flush=True,
    )
    for seed in selected:
        b.setup(seed)
        for name, probe in models().items():
            fit_one(seed, name, probe, net, data, dev_data, basis, pace, digest(state))
        fitted(seed)
    print("fit complete", stamp(), "peak", pace.maximum, "rest", pace.rest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    with threadpool_limits(3):
        run(parser.parse_args().seed)
