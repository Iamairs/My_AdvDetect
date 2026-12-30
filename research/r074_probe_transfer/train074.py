"""只在 17° 正常拟合图上重做 H，另保留完全不依赖分类器的像素目标。"""
import hashlib
import platform
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import (TR, CFG, TARGETS, DEV, OUT, BATCH, SEEDS, data, signatures, classifier,
                     Readout, path_for, load_probe, b, h, op, clean_fit, check, stamp, read,
                     write, digest, hash_array, paced, save_torch)


def binding():
    return dict(code=signatures("train074.py"), archived=[h.fitted(seed) for seed in SEEDS])


def schedule(seed, x, scale):
    # 与 ordinary073.fit_network 使用相同的初始化顺序和两个相互独立的随机数流。
    b.setup(seed)
    probe = op.models()[h.PARENT].to(DEV).train()
    torch.manual_seed(seed + 100 * (list(op.T["steps"]).index(h.PARENT) + 1))
    g = torch.Generator(device=DEV).manual_seed(seed + h.MS["train_offset"])
    aug = torch.arange(BATCH, device=DEV) % h.CFG["train"]["unchanged_every"] != 0

    def draw():
        ids = torch.randint(len(x), (BATCH,), device=DEV)
        parity = int(torch.randint(2, ()).item())
        a = x[ids].clone()
        a[aug] = h.noisy(a[aug], scale, g)
        return a, parity
    return probe, aug, draw


def train(seed, name, feature, x, sigma, pace, lock):
    audit = name == "resnet18"
    dest = path_for(seed, name)
    record = OUT / "training/audit.json" if audit else dest.with_suffix(".json")
    if record.exists():
        meta = read(record)
        check(meta["recipe"] == lock and meta["sha"] == digest(dest), (seed, name))
        return meta
    check(not (OUT / "training/frozen.json").exists(), "locked")
    probe, aug, draw = schedule(seed, x, sigma)
    opt = torch.optim.AdamW(probe.parameters(), lr=op.T["lr"], weight_decay=op.T["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TR["steps"], op.T["min_lr"])
    rows, series = [], []
    stream = hashlib.sha256()
    start = time.monotonic()
    print(stamp(), name, seed, "start", flush=True)
    for step in range(1, TR["steps"]+1):
        with paced(pace):
            a, parity = draw()
            stream.update(bytes([parity]))
            stream.update(a.detach().cpu().numpy().tobytes())
            with torch.no_grad():
                ref = a if feature is None else feature(a, False)
            y = op.mirror(a, probe, parity)
            if feature is None:
                loss = (y-ref).square().flatten(1).mean(1)
            else:
                loss = (feature(y, False)-ref).square().mean(1)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), op.T["clip"], error_if_nonfinite=True)
            opt.step()
            sch.step()
            series.append(torch.stack([loss[~aug].detach().mean(), loss[aug].detach().mean()]))
        if step % op.T["log_interval"] == 0 or step == TR["steps"]:
            raw, noise = torch.stack(series).mean(0).cpu().tolist()
            row = dict(step=step, normal=raw, noisy=noise, peak=pace.maximum)
            rows.append(row)
            print(stamp(), name, seed, row, "cool", round(pace.rest, 1), flush=True)
            series.clear()
    if feature is not None:
        check(not feature.net.training and all(p.grad is None and not p.requires_grad
                                               for p in feature.net.parameters()), "frozen classifier")
    diff = None
    if audit:
        other = load_probe(seed, name)
        diff = max((v-other.state_dict()[k]).abs().max().item() for k,v in probe.state_dict().items())
        check(diff < 1e-6, ("H replay mismatch", diff))
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        save_torch(dest, probe.cpu().state_dict())
    meta = dict(elapsed_seconds=round(time.monotonic()-start, 3), at=stamp(), seed=seed,
                source=name, stream=stream.hexdigest(), sha=digest(dest), recipe=lock,
                sigma=sigma, audit_max_error=diff, log=rows)
    write(record, meta)
    print("complete", name, seed, meta["sha"], "audit_max", diff, flush=True)
    return meta


def trained():
    file = OUT / "training/frozen.json"
    info = read(file)
    check(info["recipe"] == binding(), "training code")
    for name, sha in info["files"].items():
        path = file.parent / name
        check(digest(path) == sha, name)
        if path.name != "audit.json":
            check(read(path)["sha"] == digest(path.with_suffix(".pt")), name)
    return digest(file)


def run():
    b.setup()
    if (OUT / "training/frozen.json").exists():
        print(trained())
        return
    d = data()
    lock = binding()
    pace = d.Pace()
    x, dev = clean_fit(d)
    check(hash_array(x.cpu().numpy()) == CFG["fit_sha"], "512 chips")
    sigma = h.noise_scale(x)
    for seed in SEEDS:
        check(sigma == read(h.files(seed)[2])["sigma"], "noise scale")
    print(stamp(), "normal inputs", x.shape, sigma, "model checks", flush=True)
    files, streams, checks = {}, {}, {}
    for name in ("resnet18", "vgg19", "pixel"):
        feature = Readout(name, classifier(name)) if name in TARGETS else None
        if feature is not None:
            checks[name] = feature.verify(dev[:BATCH])
            print(name, checks[name], flush=True)
        group = [TR["audit_resnet_seed"]] if name == "resnet18" else SEEDS
        for seed in group:
            result = train(seed, name, feature, x, sigma, pace, lock)
            check(result["stream"] == streams.setdefault(seed, result["stream"]), "mismatched batches")
            filename = "audit.json" if name == "resnet18" else f"{seed}/{name}.json"
            files[filename] = digest(OUT / "training" / filename)
        del feature
        torch.cuda.empty_cache()
    check(lock == binding(), "binding changed")
    write(OUT / "training/frozen.json", dict(recipe=lock, files=files, at=stamp(), checks=checks,
          fit=CFG["fit_sha"], sigma=sigma, dataset=d.manifest()["dataset_version"],
          split=b.manifest(d), torch=str(torch.__version__), python=platform.python_version(),
          numpy=np.__version__, hardware=torch.cuda.get_device_name(), peak_C=pace.maximum,
          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, seconds_cooling=pace.rest))
    print("training locked", trained(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(b.R["threads"]):
        run()
