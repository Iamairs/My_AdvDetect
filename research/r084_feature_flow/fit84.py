"""Fit a time-conditioned field and a capacity-matched single-regression control on normal pairs."""
import copy
import shutil
import sys
import time

from common84 import (P, T, OUT, HERE, TIMES, Velocity, archive, check, digest, endpoints,
                      fit_baselines, interpolation, norm_state, normal_sets, np, save, signature,
                      torch, trained, write)


def dataset(pack, params):
    a, b = endpoints(pack)
    # The affine coordinate transform is shared by the two endpoints. Targets use original units.
    arrays = (norm_state(a, params), (b - a) / params["scale"], b - a)
    return tuple(torch.as_tensor(z, dtype=torch.float32, device=T["device"]) for z in arrays)


def sample_time(r, variant):
    if variant == "regression":
        return torch.zeros_like(r)
    check(variant == "flow", variant)
    p = T["endpoint_probability_each"]
    check(0 <= p < .5, "time weights")
    return ((r-p) / (1.-2.*p)).clamp(0., 1.)


@torch.no_grad()
def validate(net, dev, variant):
    a, delta, target = dev
    times = TIMES if variant == "flow" else [0.]
    mse = []
    for time_point in times:
        t = a.new_full((len(a), 1), float(time_point))
        pred = net(interpolation(a, delta, t), t)
        mse.append(float((pred - target).square().mean()))
    return mse


def train(variant, fit, dev):
    torch.manual_seed(T["seed"])
    net = Velocity().to(T["device"])
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["min_lr"])
    a, delta, target = fit
    history, best = [], float("inf")
    for epoch in range(1, T["epochs"]+1):
        total = 0.
        for ii in torch.randperm(len(a)).split(T["batch"]):
            # Both variants see the same batches and initial weights.
            t = sample_time(torch.rand(len(ii), 1, device=a.device), variant)
            opt.zero_grad(set_to_none=True)
            u = net(interpolation(a[ii], delta[ii], t), t)
            loss = (u - target[ii]).square().mean()
            loss.backward()
            opt.step()
            total += len(ii) * float(loss.detach())
        errors = validate(net, dev, variant)
        val = float(np.mean(errors))
        history.append(dict(variant=variant, epoch=epoch, fit=total / len(a),
                            dev=val, lr=opt.param_groups[0]["lr"]))
        if val < best:
            best, chosen, state = val, dict(epoch=epoch, mse=val, by_time=errors), copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 20 == 0:
            print(variant, epoch, "train", round(total/len(a), 6), "dev", round(val, 6), flush=True)
        sched.step()
    torch.save(state, OUT / (variant + ".pt"))
    return history, chosen


def main():
    if (OUT / "fit.json").exists():
        print("Verified", trained()[2]["chosen"])
        return
    OUT.mkdir(exist_ok=True, parents=True)
    torch.use_deterministic_algorithms(True)
    data, head, scenes = normal_sets()
    params = fit_baselines(data["fit"], head, scenes)
    fit, dev = [dataset(data[k], params) for k in ("fit", "dev")]
    np.savez_compressed(OUT / "params.npz", **params)
    history, chosen = [], {}
    for variant in T["variants"]:
        start = time.perf_counter()
        table, chosen[variant] = train(variant, fit, dev)
        history += table
        chosen[variant]["seconds"] = time.perf_counter() - start
    save("training.csv", history)
    shutil.copyfile(HERE / "protocol.yaml", OUT / "protocol.yaml")
    files = ["training.csv", "params.npz", "protocol.yaml", *(k+".pt" for k in T["variants"])]
    groups = {k: dict(n=len(d["scene"]), scenes=len(set(d["scene"]))) for k, d in data.items()}
    write(OUT / "fit.json", dict(code=signature(), files={k: digest(OUT / k) for k in files},
          chosen=chosen, data=archive.P["manifest_sha"], weight=archive.P["weight_sha"],
          inventory=archive.P["inventory_sha"], base=P["base"], groups=groups, seed=T["seed"],
          parameters=sum(p.numel() for p in Velocity().parameters()), python=sys.version,
          torch=str(torch.__version__), numpy=np.__version__))
    print("fit", trained()[2]["chosen"])


if __name__ == "__main__":
    main()
