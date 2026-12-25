"""Single-scale posterior mean estimator fitted only to 17-degree amplitude chips."""

import argparse
import time

import numpy as np
import torch
from torch import nn

from study import DEV, OUT, P, Pace, checked, clean, digest, read, require, signatures, write

T = P["train"]


class Denoiser(nn.Module):
    def __init__(self, level):
        super().__init__()
        self.sigma = level / 255.0
        seq = []
        for j in range(T["layers"]):
            last = j == T["layers"] - 1
            seq.append(nn.Conv2d(T["width"] if j else 1, 1 if last else T["width"], 3, padding=1))
            if not last:
                seq.append(nn.SiLU())
        nn.init.zeros_(seq[-1].weight)
        nn.init.zeros_(seq[-1].bias)
        self.body = nn.Sequential(*seq)

    def predict_noise(self, y):
        return self.body(y / T["input_scale"])

    def forward(self, y):
        # No clipping or quantization of y. Project only the output to the known image support.
        return (y - self.sigma * self.predict_noise(y)).clamp(0, 1)


def model_path(level):
    return OUT / "fit" / f"sigma_{level}.pt"


def load_denoiser(level):
    p = model_path(level)
    record = read(p.with_suffix(".json"))
    require(record["level"] == level and record["source"] == signatures("denoise.py"), p)
    model = Denoiser(level)
    model.load_state_dict(torch.load(checked(p, record["sha256"]), map_location="cpu", weights_only=True))
    return model.to(DEV, memory_format=torch.channels_last).eval().requires_grad_(False)


def patches(x, rng):
    b, d = T["batch"], T["patch"]
    ids = torch.randint(len(x), (b, 1, 1), device=DEV, generator=rng)
    starts = torch.randint(x.shape[-1] - d + 1, (2, b, 1, 1), device=DEV, generator=rng)
    offsets = torch.arange(d, device=DEV)
    return x[ids, 0, starts[0] + offsets[:, None], starts[1] + offsets[None, :]][:, None]


@torch.no_grad()
def validate(model, dev, pace):
    rng = torch.Generator(device=DEV).manual_seed(P["score"]["dev_seed"])
    mse = []
    for x in dev.split(P["batch"]):
        pace()
        y = x + torch.randn(x.shape, device=DEV, generator=rng) * model.sigma
        mse.append((model(y) - x).square().mean((1, 2, 3)))
    return float(torch.cat(mse).mean()) / model.sigma ** 2


def fit(level, train, dev, pace):
    seed = T["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator(device=DEV).manual_seed(seed)
    model = Denoiser(level).to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["steps"], eta_min=T["min_lr"])
    # Ignore patch margins to avoid learning a crop boundary. No geometric augmentation.
    m = T["layers"]
    target = model_path(level)
    target.parent.mkdir(exist_ok=True, parents=True)
    loss_log = []
    history = []
    start = time.monotonic()
    for step in range(1, T["steps"] + 1):
        pace()
        x = patches(train, rng)
        noise = torch.randn(x.shape, device=DEV, generator=rng)
        y = x + model.sigma * noise
        opt.zero_grad(set_to_none=True)
        error = model.predict_noise(y) - noise
        loss = error[:, :, m:-m, m:-m].square().mean()
        loss.backward()
        opt.step()
        sched.step()
        loss_log.append(loss.detach())
        if step % T["log_every"] == 0 or step == T["steps"]:
            value = float(torch.stack(loss_log).mean())
            loss_log.clear()
            require(np.isfinite(value), "training diverged")
            dev_ratio = validate(model, dev, pace)
            elapsed = time.monotonic() - start
            history.append(dict(step=step, train_ratio=value, dev_ratio=dev_ratio, seconds=elapsed))
            print("sigma", level, "step", step, "train/dev MSE relative to injected variance",
                  round(value, 5), round(dev_ratio, 5), round(elapsed, 1), "s", pace.maximum, "C", flush=True)
            write(target.with_suffix(".progress.json"), history)
    # Fixed final step for every scale. The learning curve never selects a checkpoint.
    torch.save(model.state_dict(), target)
    write(target.with_suffix(".json"), dict(
        source=signatures("denoise.py"), level=level, history=history, sha256=digest(target),
        parameters=sum(p.numel() for p in model.parameters()), device=torch.cuda.get_device_name(),
        torch=str(torch.__version__), peak_mib=torch.cuda.max_memory_allocated() / (2 ** 20)))
    load_denoiser(level)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--levels", type=int, choices=T["sigmas_255"], nargs="+", default=T["sigmas_255"])
    torch.set_num_threads(2)
    pace = Pace()
    tr, va = [torch.from_numpy(clean(k)).to(DEV) for k in ("fit", "dev")]
    for level in args.parse_args().levels:
        fit(level, tr, va, pace)
