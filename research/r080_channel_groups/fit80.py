"""Fit and freeze using only normal MSTAR features; no test scores read here."""
import math
import subprocess
import time

from common80 import (CFG, OUT, P, D, K, C, inventory, load, validate, measurements,
                      difference, upper, md_fit, score, calibrate, signature,
                      check, write, digest, np)
import torch
from scipy.optimize import linear_sum_assignment

DEVICE = CFG["device"]


def assign(s):
    cost = -s.detach().cpu().numpy()
    rows, cols = linear_sum_assignment(np.repeat(cost, D // K, axis=1))
    check(np.array_equal(rows, np.arange(D)), "assignment")
    return cols // (D // K)


def gate(s, temperature):
    # Hard equal capacities on forward pass, entropic relaxation for backpropagation.
    ids = torch.as_tensor(assign(s), device=s.device)
    hard = torch.zeros_like(s).scatter_(1, ids[:, None], 1)
    soft = torch.softmax(s / temperature, dim=1)
    for _ in range(CFG["sinkhorn_iterations"]):
        soft = soft * ((D // K) / soft.sum(0, keepdim=True))
        soft = soft / soft.sum(1, keepdim=True)
    return hard + (soft - soft.detach())


def temperature():
    value = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        encoding="utf-8")
    return int(value.splitlines()[0])


def fit_one(seed, inputs, dev):
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    logits = torch.nn.Parameter(CFG["init_sd"] * torch.randn((D, K), generator=rng, device=DEVICE))
    opt = torch.optim.Adam([logits], lr=CFG["learning_rate"])
    steps = CFG["steps"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps,
                                                       eta_min=CFG["min_learning_rate"])
    x, w, full, expected = [torch.as_tensor(v, device=DEVICE, dtype=torch.float32) for v in inputs]
    n = math.ceil(len(x) * CFG["top_fraction"])
    initial = assign(logits)
    history = []
    best = None
    t_start = time.perf_counter()
    max_temp = 0
    for step in range(steps + 1):
        if step % CFG["interval"] == 0 or step == steps:
            groups = assign(logits)
            tails = [upper(difference(p, groups)[0]) for p in (inputs, dev)]
            history.append(dict(step=step, train=tails[0], dev=tails[1]))
            if best is None or tails[1] < best[0]:
                best = tails[1], step, groups.copy()
        if step == steps:
            break
        if step % 100 == 0:
            t = temperature()
            max_temp = max(max_temp, t)
            while t >= CFG["temp_limit_c"]:
                time.sleep(1.0)
                t = temperature()
        frac = step / (steps - 1)
        begin, end = CFG["temperature"]
        temp = begin * (end / begin) ** frac
        first, last = CFG["noise"]
        scale = first + frac * (last - first)
        noise = -torch.empty_like(logits).exponential_(generator=rng).log()
        mask = gate(logits + scale * noise, temp)
        means = ((x[None] * mask.T[:, None, :]) @ w) * K
        loss = ((means - full).square().sum(2).mean(0) / expected).topk(n).values.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    detail = dict(seed=seed, selected=best[1], seconds=time.perf_counter() - t_start,
                  max_sampled_c=max_temp, history=history)
    print(seed, "random dev", round(history[0]["dev"], 5), "best", best[1],
          round(best[0], 5), "seconds", round(detail["seconds"], 1), flush=True)
    return initial, best[2], detail


def main():
    torch.set_num_threads(CFG["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    check(not (OUT / "lock.json").exists(), "existing lock, do not overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    head = load("head", inv)
    fit, dev, cal = [load(tag, inv) for tag in ("fit", "dev", "cal17")]
    seen = set()
    audit = {}
    for tag, pack in zip(("fit", "dev", "cal17"), (fit, dev, cal)):
        check(P["counts"][tag] == len(pack["z"]), tag)
        scenes = set(pack["scene"])
        check(not seen.intersection(scenes), "overlap")
        seen.update(scenes)
        audit[tag] = dict(n=len(pack["z"]), scenes=len(scenes), max_error=validate(pack, head))
    params = dict(head)
    a = measurements(fit["deep"], head)
    b = measurements(dev["deep"], head)
    records = []
    for seed in P["seeds"]:
        rnd, best, rec = fit_one(seed, a, b)
        params[f"random_{seed}"], params[f"learned_{seed}"] = rnd, best
        records.append(rec)
    means = np.stack([a[0][fit["pred"] == j].mean(0) for j in range(C)])
    means_parts = measurements(means, head)
    rng = np.random.default_rng(P["means_control"]["seed"])
    options = [rng.permutation(np.repeat(np.arange(K), D // K))
               for _ in range(P["means_control"]["trials"])]
    chosen = np.argmin([difference(means_parts, g)[0].max() for g in options])
    params["class_means"] = options[chosen]
    print("class_means", chosen, "dev", upper(difference(b, options[chosen])[0]))
    for key in ("deep", "signed"):
        values = md_fit(fit[key], fit["label"])
        for k, v in zip(("mu", "sd", "means", "inv"), values):
            params[key + "_" + k] = v
    names, dev_scores = score(dev, params)
    cal_names, cal_scores = score(cal, params)
    check(names == cal_names, "method order")
    cuts = calibrate(cal_scores)
    np.savez(OUT / "frozen.npz", **params, threshold=cuts, names=names)
    np.savez_compressed(OUT / "clean.npz", development=dev_scores, calibration=cal_scores)
    write(OUT / "training.json", dict(records=records, data=audit, mean_index=int(chosen)))
    lock = dict(code=signature(), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                model=P["model"], files={n: digest(OUT / n)
                for n in ("frozen.npz", "training.json", "clean.npz")}, methods=names,
                cal_false_reject=(cal_scores > cuts).sum(0).tolist())
    write(OUT / "lock.json", lock)
    print("Locked", len(names), "scores", digest(OUT / "lock.json"))


if __name__ == "__main__":
    main()
