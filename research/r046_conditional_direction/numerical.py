"""Independent derivative, input pairing and latency checks. Timing excludes data I/O."""

import argparse
import time
import numpy as np
import torch

from capture import noise_block, scores_for
from denoise import load_denoiser
from directions import direction, dot, gap
from metrics046 import table
from scoring import S, one_draw, directional_variance
from study import DEV, MODELS, OUT, P, Pace, classifier, clean, read, require


def check_derivative(den, net, x, noise):
    y = x + noise * den.sigma
    step = S["fd_step"]
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        d = den(y)
    u, length, _, _ = direction(net, d)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        fd = (den(y + step*u) - den(y - step*u)) / (2*step)
        result = dot(fd, u)
        yy = y.detach().requires_grad_(True)
        value = directional_variance(den(yy), yy, u)
    # Independent CPU reductions in double precision at fixed d and u.
    numerator = ((x.cpu().double() - d.cpu().double()) * u.cpu().double()).flatten(1).sum(1).square()
    denominator = den.sigma**2 * value.cpu().double().clamp_min(S["slope_floor"])
    manual = numerator / denominator
    check = (result - value).abs()
    main = one_draw(net, den, x, noise, None, controls=False)
    return dict(slope=value.cpu().numpy(), fd=result.cpu().numpy(), error=check.cpu().numpy(),
                manual=manual.cpu().numpy(), score=main.cpu().numpy(), grad=length.cpu().numpy())


@torch.no_grad()
def timed(net, den, point, k, mode, seed):
    # Includes RNG, business prediction and every additional pass used by that decision.
    rng = torch.Generator(device=point.device).manual_seed(seed)
    z = net(point)
    if mode == "classifier":
        return z.argmax(1)
    values = []
    for _ in range(k):
        noise = torch.randn(point.shape, device=point.device, generator=rng)
        if mode == "standard":
            values.append(one_draw(net, den, point, noise, z, controls=False))
        else:
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                d = den(point + den.sigma * noise)
            if mode == "gap_change":
                zd = net(d)
                pair = zd.topk(2, 1).indices
                values.append((gap(z, pair) - gap(zd, pair)).abs())
            elif mode == "proj":
                u, _, _, _ = direction(net, d)
                values.append(dot(point - d, u).square())
            else:
                raise ValueError(mode)
    return torch.stack(values).mean(0)


def measure(net, den, x, pace):
    times = []
    for n in (1, P["batch"]):
        case = x[:n]
        modes = ["classifier", "gap_change", "proj", "standard"]
        rng = np.random.default_rng(S["seed"])
        for j in range(-S["timing_warmup"], S["timing_iterations"]):
            for key in rng.permutation(modes):
                pace()
                torch.cuda.synchronize()
                current = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                timed(net, den, case, S["repeats"], key, j + S["seed"])
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start)*1000 / n
                if j >= 0:
                    times.append(dict(batch=n, iteration=j, method=key, ms=ms,
                                      peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                      extra_mib=(torch.cuda.max_memory_allocated()-current)/2**20))
    return times


def main(names, latency):
    torch.set_num_threads(2)
    level = read(OUT / "selection.json")["chosen"]
    den = load_denoiser(level)
    normal = clean("normal")
    x = torch.from_numpy(normal[:P["batch"]]).to(DEV)
    a = noise_block(np.arange(len(x)), x.shape[1:], S["repeats"], S["seed"])
    rows, checks = [], []
    pace = Pace()
    for name in names:
        net = classifier(name)
        for j, noise in enumerate(a):
            pace()
            res = check_derivative(den, net, x, noise)
            require(np.allclose(res["manual"], res["score"], rtol=1e-4, atol=1e-5), name)
            if (OUT / "scores" / name / "normal.npz").exists():
                recorded = scores_for(name, "normal")["standard"][:len(x), j]
                require(np.allclose(recorded, res["score"], rtol=1e-4, atol=1e-5), "replay")
            checks.extend(dict(model=name, draw=j, row=i, **{k: v[i] for k, v in res.items()})
                          for i in range(len(x)))
        if latency:
            rows.extend(dict(model=name, **r) for r in measure(net, den, x, pace))
        print("verified", name, flush=True)
        del net
    df = table("derivatives", checks)
    print(df.groupby("model").error.agg(["median", "max"]))
    if latency:
        rows = table("runtime", rows)
        summary = rows.groupby(["model", "batch", "method"]).agg(
            median_ms=("ms", "median"), p90_ms=("ms", lambda x: x.quantile(.90)),
            peak_mib=("peak_mib", "max"), extra_mib=("extra_mib", "max")).reset_index()
        table("runtime_summary", summary)
        print(summary[summary.batch == 1].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    main(args.models, args.time)
