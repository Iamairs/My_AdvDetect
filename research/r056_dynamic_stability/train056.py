"""Train the inpainting model on the 17-degree normal split. The classifier stays frozen."""

import math
import time
import numpy as np
import torch
from torch.nn import functional as F

from base056 import (
    P,
    R,
    ROOT,
    DEV,
    OUT,
    NET,
    reader,
    check,
    classifier,
    validate,
    hash_array,
    digest,
    signed,
    write,
    read,
    paced,
)
from advdetect.detectors.baselines.dss_repair import Repair, input_gradient, mask_from_gradient

C = P["training"]
WEIGHTS = OUT / "inpainting" / "repair.pt"
META = WEIGHTS.with_suffix(".json")


def binding():
    return dict(
        dataset=P["manifest"],
        model=NET,
        weight=P["weight"],
        source=signed("train056.py"),
        implementation=digest(ROOT / "src/advdetect/detectors/baselines/dss_repair.py"),
    )


def load_repair(device=DEV):
    meta = read(META)
    check(all(meta[k] == v for k, v in binding().items()), "repair binding")
    check(digest(WEIGHTS) == meta["sha256"], "repair checkpoint")
    model = Repair(C)
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    return model.to(device).eval().requires_grad_(False)


def source(d, net, key, pace):
    x = d.clean(key)
    validate(x)
    check(len(x) == P["normal_" + key], key)
    tensor = torch.from_numpy(x).to(DEV)
    masks = []
    for batch in tensor.split(R["batch"]):
        with paced(pace):
            _, g = input_gradient(net, batch)
            check(torch.isfinite(g).all(), key)
            masks.append(mask_from_gradient(g, P["mask_fraction"]))
    mask = torch.cat(masks)
    ratio = (1 - mask).flatten(1).mean(1)
    print(key, len(x), "masked", float(ratio.min()), float(ratio.max()), flush=True)
    check(ratio.max() < 0.05, "large gradient ties")
    return tensor, mask, dict(n=len(x), images=hash_array(x), mask=hash_array(mask.cpu().numpy()))


@torch.no_grad()
def evaluate(model, x, mask, pace):
    model.eval()
    counts = np.zeros(4)
    for a, m in zip(x.split(C["batch"]), mask.split(C["batch"]), strict=True):
        with paced(pace):
            z = model(a * m, m).clamp(0, 1)
            diff = (z - a).abs()
            counts += np.array(
                [
                    float((diff * (1 - m)).sum()),
                    float((1 - m).sum()),
                    float((diff * m).sum()),
                    float(m.sum()),
                ]
            )
    return counts[0] / counts[1], counts[2] / counts[3]


@torch.no_grad()
def local_mean(x, m):
    num = F.avg_pool2d(x * m, 3, 1, 1)
    den = F.avg_pool2d(m, 3, 1, 1)
    pred = torch.where(den > 0, num / den.clamp_min(1e-5), torch.full_like(x, C["input_mean"]))
    return float(((pred - x).abs() * (1 - m)).sum() / (1 - m).sum())


def train():
    if WEIGHTS.exists() and META.exists():
        load_repair()
        print("verified existing best checkpoint", read(META)["best"])
        return
    d = reader()
    torch.manual_seed(C["seed"])
    np.random.seed(C["seed"])
    net = classifier(d)
    pace = d.Pace()
    start = time.monotonic()
    x, mask, train_id = source(d, net, "fit", pace)
    dev, dev_mask, dev_id = source(d, net, "dev", pace)
    check(len(dev) == C["evaluation_n"] and C["masks"] == ["signed", "random"], "split/config")
    check(C["optimizer"] == "adam" and C["monitor"] == "signed_hole_mae", "training schedule")
    check(
        not {a["parent_scene"] for a in d.records()["fit"]}
        & {a["parent_scene"] for a in d.records()["dev"]},
        "dev leakage",
    )
    del net
    model = Repair(C).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C["epochs"], eta_min=C["min_lr"])
    reference = local_mean(dev, dev_mask)
    print("dev local masked MAE", reference, flush=True)
    audit = dict(
        **binding(),
        fit=train_id,
        dev=dev_id,
        parameters=sum(p.numel() for p in model.parameters()),
        reference=reference,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
    )
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best = math.inf
    best_epoch = 0
    for epoch in range(1, C["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(x), device=DEV)
        running = 0
        for idx in perm.split(C["batch"]):
            with paced(pace):
                a = x[idx]
                random = (torch.rand_like(a) > P["mask_fraction"]).to(a.dtype)
                sel = torch.rand((len(idx), 1, 1, 1), device=DEV) < 0.5
                m = torch.where(sel, mask[idx], random)
                opt.zero_grad(set_to_none=True)
                z = model(a * m, m)
                loss = ((z - a).abs() * (C["loss_valid"] * m + C["loss_hole"] * (1 - m))).mean()
                loss.backward()
                opt.step()
                running += loss.detach().item() * len(idx)
        lr = sched.get_last_lr()[0]
        sched.step()
        if epoch % C["validate_every"]:
            continue
        hole, valid = evaluate(model, dev, dev_mask, pace)
        check(np.isfinite([running, hole, valid]).all(), "inpainting loss")
        row = dict(
            epoch=epoch,
            loss=running / len(x),
            signed_hole_mae=hole,
            valid_mae=valid,
            lr=lr,
            seconds=time.monotonic() - start,
            peak_C=pace.maximum,
            thermal_wait=pace.rest,
        )
        history.append(row)
        if hole < best:
            best = hole
            best_epoch = epoch
            tmp = WEIGHTS.with_suffix(".part")
            torch.save(model.state_dict(), tmp)
            tmp.replace(WEIGHTS)
        print(
            epoch,
            "loss %.5f hole %.5f known %.5f %.1fs %dC"
            % (row["loss"], hole, valid, row["seconds"], pace.maximum),
            flush=True,
        )
        write(
            META.parent / "training_progress.json", dict(**audit, best=best_epoch, history=history)
        )
        if epoch - best_epoch >= C["early_stop"]:
            break
    write(META, dict(**audit, best=best_epoch, history=history, sha256=digest(WEIGHTS)))
    check(abs(evaluate(load_repair(), dev, dev_mask, pace)[0] - best) < 1e-6, "checkpoint replay")
    print("reloaded best inpainting weights", best_epoch, best, flush=True)


if __name__ == "__main__":
    train()
