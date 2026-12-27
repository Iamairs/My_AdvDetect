"""One normal-only fit, no development or detection scores used to choose its weights."""
import sys
import time

import numpy as np
import torch

from likelihood060 import center, ridge_fit, reference
from model060 import (
    D, DEV, INFO, M, N, OUT, T, ResponseHead, check, checked_model, contrast_basis, descriptors,
    digest, hash_array, joint_loss, locked, observe, paced, random_masks, read, setup, signature,
    source, validate, write,
)

FIT = OUT / "fit"
MODEL = FIT / "head.pt"
REF = FIT / "baselines.npz"
META = FIT / "manifest.json"


def identity():
    return signature("likelihood060.py", "fit060.py")


def inputs(d, role):
    ids = np.asarray(read(locked("fit.json"))[role], dtype=int)
    rec = d.records()[role]
    scene = np.asarray([rec[i]["parent_scene"] for i in ids])
    images = d.clean(role)[ids]
    validate(images)
    check(len(images) == len(np.unique(ids)) == D["train" if role == "fit" else "dev"], role)
    info = dict(ids=ids.tolist(), scene=scene.tolist(), nscenes=len(set(scene)), pixels=hash_array(images))
    return torch.from_numpy(images).to(DEV), info


def reload(net):
    meta = read(META)
    check(meta["code"] == identity() and meta["weights"] == digest(MODEL), "wrong head")
    check(meta["reference"] == digest(REF) and meta["classifier"] == INFO["weight"], "wrong reference")
    state = torch.load(MODEL, map_location=DEV, weights_only=True)
    head = ResponseHead(net.backbone.fc.weight).to(DEV)
    check(torch.equal(state["classes"], head.classes), "different classifier")
    head.load_state_dict(state, strict=True)
    with np.load(REF, allow_pickle=False) as f:
        ref = dict(f)
    return head.eval().requires_grad_(False), ref, meta


def batches(net, x, masks, order, pace):
    """All predictors see the same frozen features, targets and mask schedule."""
    for start in range(0, len(x), T["batch"]):
        ix = order[start:start + T["batch"]]
        with paced(pace):
            rows = torch.as_tensor(ix, device=DEV)
            m = masks[ix].to(DEV)
            h, _, y = observe(net, x[rows], m)
            yield ix, h, m, y, descriptors(h, m)


@torch.no_grad()
def reference_set(net, head, x, pace):
    head.eval()
    rng = np.random.default_rng(T["corr_seed"])
    data = {"x": [], "y": [], "mu": [], "cov": []}
    for _ in range(T["corr_passes"]):
        masks = random_masks(len(x), rng)
        for _, h, m, y, design in batches(net, x, masks, np.arange(len(x)), pace):
            mean, cov = head(h, m)
            for key, val in zip(data, (design, y, mean, cov), strict=True):
                data[key].append(val.cpu().numpy())
    return {k: np.concatenate(v) for k, v in data.items()}


def main():
    setup()
    begin = time.monotonic()
    d = source()
    pace, net = d.Pace(), checked_model()
    check(not net.training and all(not p.requires_grad for p in net.parameters()), "frozen classifier")
    x, static = inputs(d, "fit")
    check(static["nscenes"] == read(locked("fit.json"))["nscenes"][0], "train scenes")
    head = ResponseHead(net.backbone.fc.weight).to(DEV)
    count = sum(p.numel() for p in head.parameters())
    print("fit", len(x), static["nscenes"], "parameters", count, "device", torch.cuda.get_device_name(), flush=True)
    q = contrast_basis().to(DEV, torch.float32)
    rng = np.random.default_rng(T["seed"])
    plan = random_masks(len(x)*T["epochs"], np.random.default_rng(M["mask_seed"])).reshape(
        T["epochs"], len(x), 2, M["side"], M["side"])
    check(T["optimizer"] == "AdamW" and len(x) % T["batch"] == 0, "schedule")
    opt = torch.optim.AdamW(head.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    end = T["epochs"]*len(x)//T["batch"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, end, eta_min=T["min_lr"])
    training, designs, observed = [], [], []
    for epoch, masks in enumerate(plan, start=1):
        order = rng.permutation(len(x))
        total = 0.0
        for ix, h, m, y, design in batches(net, x, masks, order, pace):
            mean, cov = head(h, m)
            loss = joint_loss(y, mean, cov, q)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), T["clip_norm"], error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            designs.append(design.cpu().numpy())
            observed.append(y.cpu().numpy())
            total += len(ix)*float(loss.detach())
        training.append(total/len(x))
        if epoch == 1 or epoch % T["report_every"] == 0:
            print("epoch", epoch, "joint NLL per coordinate", round(training[-1], 5),
                  "seconds", round(time.monotonic()-begin, 1), "peak", pace.maximum, flush=True)
    check(all(p.grad is None for p in net.parameters()), "teacher gradients")
    targets = np.concatenate(observed)
    regression = ridge_fit(np.concatenate(designs), targets)
    normal = reference_set(net, head, x, pace)
    baselines = reference(normal["x"], normal["y"], normal["mu"], normal["cov"], regression)
    check(all(np.isfinite(v).all() for v in baselines.values()), "reference parameters")
    FIT.mkdir(exist_ok=True, parents=True)
    torch.save(head.state_dict(), MODEL)
    np.savez_compressed(REF, **baselines)
    stamp = dict(code=identity(), classifier=INFO["weight"], data=D["name"], dataset=INFO["digest"],
                 train=static, steps=end, parameters=count, inputs=hash_array(plan.numpy()),
                 target_digest=hash_array(targets), target_rms=float(np.sqrt(np.mean(center(targets)**2))),
                 loss=training, weights=digest(MODEL), reference=digest(REF), ref_tasks=len(normal["x"]),
                 peak=pace.maximum, seconds=time.monotonic()-begin, torch=str(torch.__version__),
                 python=sys.version.split()[0], numpy=np.__version__, device=torch.cuda.get_device_name())
    write(META, stamp)
    reloaded, comp, _ = reload(net)
    for k, p in reloaded.state_dict().items():
        check(torch.equal(p, head.state_dict()[k]), "reload: " + k)
    check(all(np.array_equal(v, comp[k]) for k, v in baselines.items()), "reload reference")
    print("verified", stamp["weights"][:12], "seconds", round(stamp["seconds"], 2),
          "target rms", stamp["target_rms"], "fixed corr range",
          baselines["rho"].min(), baselines["rho"].max(), flush=True)


if __name__ == "__main__":
    main()
