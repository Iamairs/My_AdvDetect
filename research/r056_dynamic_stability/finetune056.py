"""Sensitivity to a joint inpainting objective, a detail mentioned only in draft source comments.

The exact loss and training data were not specified. Fine-tune the previous model on the 17°
training data only. The classifier remains frozen. This is not the paper's release.
"""

import time
import numpy as np
import torch
from torch.nn import functional as F

from base056 import (
    P,
    R,
    OUT,
    DEV,
    NET,
    config,
    check,
    reader,
    classifier,
    digest,
    signed,
    write,
    read,
    paced,
)
from train056 import C, META, WEIGHTS, load_repair, source

PLAN = config("followup.yaml")
OPT = PLAN["extra_training"]
TARGET = OUT / "joint_repair" / "repair.pt"
RECORD = TARGET.with_suffix(".json")


def binding():
    return dict(
        parent=digest(WEIGHTS),
        parent_meta=digest(META),
        source=signed("finetune056.py", "followup.yaml"),
        manifest=P["manifest"],
        model=NET,
        weight=P["weight"],
    )


def load_finetuned():
    saved = read(RECORD)
    check(all(saved[k] == v for k, v in binding().items()), "joint checkpoint identity")
    check(digest(TARGET) == saved["sha256"], "joint checkpoint hash")
    model = load_repair()
    model.load_state_dict(torch.load(TARGET, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def losses(model, net, a, m, true, initial):
    z = model(a * m, m)
    diff = (z - a).abs()
    pix = (diff * (C["loss_valid"] * m + C["loss_hole"] * (1 - m))).mean()
    classified = net(z.clamp(0, 1))
    ce = OPT["true_weight"] * F.cross_entropy(classified, true)
    ce = ce + OPT["predicted_weight"] * F.cross_entropy(classified, initial)
    return pix, ce, z, classified


@torch.no_grad()
def prepare(d, net, name, pace):
    a, m, identity = source(d, net, name, pace)
    record = read(META)[name]
    check(identity["images"] == record["images"], "changed train/dev images")
    true = torch.as_tensor(d.labels(name), device=DEV)
    initial = []
    for item in a.split(R["batch"]):
        with paced(pace):
            initial.append(net(item).argmax(1))
    return a, m, true, torch.cat(initial)


@torch.no_grad()
def evaluate(model, net, bundle, pace):
    model.eval()
    counts = np.zeros(8)
    for part in zip(*(v.split(OPT["batch"]) for v in bundle), strict=True):
        with paced(pace):
            a, m, true, initial = part
            pix, ce, z, logits = losses(model, net, *part)
            error = (z.clamp(0, 1) - a).abs()
            counts += np.array(
                [
                    len(a) * float(pix),
                    len(a) * float(ce),
                    float((error * (1 - m)).sum()),
                    float((1 - m).sum()),
                    float((error * m).sum()),
                    float(m.sum()),
                    (true == logits.argmax(1)).sum().item(),
                    len(a),
                ]
            )
    return dict(
        pixel=counts[0] / counts[7],
        ce=counts[1] / counts[7],
        hole_mae=counts[2] / counts[3],
        known_mae=counts[4] / counts[5],
        accuracy=counts[6] / counts[7],
    )


def train():
    R["sleep_factor"] = OPT["sleep_factor"]
    if TARGET.exists() and RECORD.exists():
        load_finetuned()
        print("verified", read(RECORD)["best"])
        return
    d = reader()
    pace = d.Pace()
    torch.manual_seed(OPT["seed"])
    check(
        OPT["loss"] == "original_pixel_plus_ce" and OPT["objective_scale"] == "initial_train_means",
        "loss settings",
    )
    check(
        OPT["true_weight"] + OPT["predicted_weight"] == 1 and OPT["target"] == "generated",
        "class targets",
    )
    check(OPT["masks"] == C["masks"] and OPT["monitor"] == "dev_objective", "training monitor")
    check(OPT["initial"] == WEIGHTS.parent.name, "parent checkpoint")
    net = classifier(d)
    model = load_repair()
    fit = prepare(d, net, "fit", pace)
    dev = prepare(d, net, "dev", pace)
    before = evaluate(model, net, fit, pace)
    original = evaluate(model, net, dev, pace)
    factor = before["pixel"] / max(before["ce"], OPT["min_average"])
    print("fit", before, "dev", original, "scale", factor, flush=True)
    meta = dict(**binding(), initial_train=before, initial_dev=original, ce_scale=factor)
    model.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=OPT["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=OPT["epochs"], eta_min=OPT["min_lr"]
    )
    best = float("inf")
    best_epoch = 0
    start = time.monotonic()
    history = []
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, OPT["epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(fit[0]), device=DEV).split(OPT["batch"]):
            with paced(pace):
                a, known, true, initial = (v[idx] for v in fit)
                rnd = (torch.rand_like(a) > P["mask_fraction"]).float()
                m = torch.where(torch.rand((len(idx), 1, 1, 1), device=DEV) < 0.5, known, rnd)
                optimizer.zero_grad(set_to_none=True)
                px, ce, _, _ = losses(model, net, a, m, true, initial)
                obj = px + factor * ce
                obj.backward()
                optimizer.step()
        scheduler.step()
        info = evaluate(model, net, dev, pace)
        loss = info["pixel"] + factor * info["ce"]
        check(np.isfinite(loss), "dev loss")
        row = dict(
            epoch=epoch,
            objective=loss,
            **info,
            seconds=time.monotonic() - start,
            peak_C=pace.maximum,
        )
        history.append(row)
        if loss < best:
            best, best_epoch = loss, epoch
            tmp = TARGET.with_suffix(".part")
            torch.save(model.state_dict(), tmp)
            tmp.replace(TARGET)
        print(
            epoch,
            "objective %.5f acc %.4f hole %.6f peak %d %.1fs"
            % (loss, info["accuracy"], info["hole_mae"], pace.maximum, row["seconds"]),
            flush=True,
        )
        write(TARGET.parent / "history.json", dict(**meta, history=history, best=best_epoch))
        if epoch - best_epoch >= OPT["early_stop"]:
            break
    check(not any(p.grad is not None for p in net.parameters()), "classifier gradient")
    write(RECORD, dict(**meta, best=best_epoch, history=history, sha256=digest(TARGET)))
    report = evaluate(load_finetuned(), net, dev, pace)
    check(abs(report["pixel"] + factor * report["ce"] - best) < 1e-5, "joint checkpoint validation")
    print("best", best_epoch, report, flush=True)


if __name__ == "__main__":
    train()
